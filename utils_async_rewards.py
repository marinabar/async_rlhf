import logging
import os, sys
from multiprocessing.util import log_to_stderr
import multiprocessing as mp
from multiprocessing import forkserver
import time

from multiprocessing.pool import Pool as _Pool
from multiprocessing.pool import worker as _pool_worker  # the stock worker
import faulthandler
from torch.distributed.elastic.multiprocessing.errors import record

faulthandler.enable(all_threads=True)

_INIT_DONE = False
def _init_once():
    global _INIT_DONE, trimesh, cKDTree, cq, np
    if _INIT_DONE:
        return
    # Fast now: modules already in sys.modules via forkserver preload
    import trimesh
    from scipy.spatial import cKDTree
    import cadquery as cq
    import numpy as np
    globals().update(trimesh=trimesh, cKDTree=cKDTree, cq=cq, np=np)
    _INIT_DONE = True


def _nd_init(user_init, user_args):
    """Runs inside each worker. Ensure the worker is non-daemonic, then
    delegate to the user's initializer if provided."""
    proc = mp.current_process()
    # Clear both the public flag and the internal config used by start() checks
    try:
        proc.daemon = False
    except Exception:
        pass
    try:
        proc._config["daemon"] = False
    except Exception:
        pass
    if user_init:
        user_init(*user_args)



class NonDaemonPool(_Pool):
    def __init__(self, processes=None, initializer=None, initargs=(),
                 maxtasksperchild=None, context=None):
        super().__init__(
            processes=processes,
            initializer=_nd_init,                 # top-level, picklable
            initargs=(initializer, initargs),     # forward user's init
            maxtasksperchild=maxtasksperchild,
            context=context,
        )

    @staticmethod
    def _repopulate_pool_static(ctx, Process, processes, pool,
                                inqueue, outqueue, initializer, initargs,
                                maxtasksperchild, wrap_exception):
        # Python 3.12-compatible: create workers via ctx.Process, then force non-daemon.
        for _ in range(processes - len(pool)):
            w = ctx.Process(
                target=_pool_worker,
                args=(inqueue, outqueue, initializer, initargs,
                      maxtasksperchild, wrap_exception),
            )
            w.name = w.name.replace("Process", "PoolWorker")
            w.daemon = False          # critical: allow workers to spawn children
            w.start()
            pool.append(w)

    # Compatibility shim for Python versions where Pool calls an instance method.
    def _repopulate_pool(self):
        return self._repopulate_pool_static(
            self._ctx, self.Process, self._processes, self._pool,
            self._inqueue, self._outqueue, self._initializer, self._initargs,
            self._maxtasksperchild, self._wrap_exception
        )


# process initializer used in case of forkserver
def init_worker():
    os.environ["OMP_NUM_THREADS"]       = "1"
    os.environ["OPENBLAS_NUM_THREADS"]  = "1"
    os.environ["MKL_NUM_THREADS"]       = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    
    import trimesh  
    from scipy.spatial import cKDTree
    import numpy as np
    import cadquery as cq

    # make them available to your metric code
    globals()['trimesh'] = trimesh
    globals()['cKDTree'] = cKDTree
    globals()['cq'] = cq
    globals()['compute_normals_metrics'] = compute_normals_metrics
    globals()['np'] = np




"""
# process initiaizer used in case of forking the main process, do not use with CUDA
def init_worker_fork():
    globals()['cq']      = cq
    globals()['trimesh'] = trimesh
    globals()['cKDTree'] = cKDTree
    globals()['compute_normals_metrics'] = compute_normals_metrics"""


def compute_iou(gt_mesh, pred_mesh):
    try:
        intersection_volume = 0
        for gt_mesh_i in gt_mesh.split():
            for pred_mesh_i in pred_mesh.split():
                intersection = gt_mesh_i.intersection(pred_mesh_i)
                volume = intersection.volume if intersection is not None else 0
                intersection_volume += volume
        
        gt_volume = sum(m.volume for m in gt_mesh.split())
        pred_volume = sum(m.volume for m in pred_mesh.split())
        union_volume = gt_volume + pred_volume - intersection_volume
        assert union_volume > 0
        return intersection_volume / union_volume
    except:
        pass


def compute_cd(pred_mesh, gt_mesh, n_points=8192):
    gt_points, _ = trimesh.sample.sample_surface(gt_mesh, n_points)
    pred_points, _ = trimesh.sample.sample_surface(pred_mesh, n_points)
    gt_distance, _ = cKDTree(gt_points).query(pred_points, k=1)
    pred_distance, _ = cKDTree(pred_points).query(gt_points, k=1)
    cd = np.mean(np.square(gt_distance)) + np.mean(np.square(pred_distance))
    return cd



def transform_real_mesh(mesh):
    if mesh is None:
        return None
    if mesh.bounds is None:
        return mesh
    mesh.apply_translation(-(mesh.bounds[0] + mesh.bounds[1]) / 2.0)  # shift to center
    mesh.apply_scale(2.0 / max(mesh.extents))  # Normalize to [-1, 1]
    return mesh


def transform_gt_mesh(mesh):
    if mesh is None:
        return None
    if mesh.bounds is None:
        return mesh
    mesh.apply_translation(-(mesh.bounds[0] + mesh.bounds[1]) / 2.0)  # shift to center
    extent = np.max(mesh.extents)
    if extent > 1e-7:
            mesh.apply_scale(1.0 / extent) # Normalize to [0, 1]
    mesh.apply_transform(trimesh.transformations.translation_matrix([0.5, 0.5, 0.5]))
    return mesh


def transform_pred_mesh(mesh):
    if mesh is None:
        return None
    if mesh.bounds is None:
        return mesh
    mesh.apply_scale(1.0 / 200)  # Normalize to [0, 1]
    mesh.apply_transform(trimesh.transformations.translation_matrix([0.5, 0.5, 0.5]))
    return mesh

def compound_to_mesh(compound):
    vertices, faces = compound.tessellate(0.001, 0.1)
    return trimesh.Trimesh([(v.x, v.y, v.z) for v in vertices], faces)


def code_to_mesh_and_brep_less_safe(code_str, var_name):
    safe_ns = {"cq": cq}
    ns=safe_ns.copy()
    #print(f"Executing code {code_str}")
    try:
        exec(code_str, ns)
        mesh = compound_to_mesh(ns[var_name].val())
        # export files if needed
        # mesh.export(mesh_path)
        return mesh
    except Exception as e:
        print(f"Error executing CadQuery code : {e}")
        return None


def get_metrics_from_single_text(text, gt_file, n_points, normalize="fixed", var_name="r"):
    import time
    gt_file = os.path.abspath(gt_file)
    base_file = os.path.basename(gt_file).rsplit('.stl', 1)[0]


    #print(f"computing metrics for file: {gt_file}", flush=True)
    
    t_cad = time.perf_counter()
    try:
        # execute cadquery code
        pred_mesh = code_to_mesh_and_brep_less_safe(text, var_name=var_name)
    except Exception as e:
        return dict(file_name=base_file, cd=None, iou=None, auc=None)
    #print(f"[TIME] cad_exec: {time.perf_counter()-t_cad:.3f}s on worker pid={os.getpid()}")

    if pred_mesh is None:
        #print("Skipping metrics: invalid prediction", flush=True)
        return dict(file_name=base_file, cd=None, iou=None, auc=None)
    t_met = time.perf_counter()
    cd, iou, auc = None, None, None
    try: 
        gt_mesh = trimesh.load_mesh(gt_file)

        if normalize == "fixed":
            gt_mesh = transform_gt_mesh(gt_mesh)
            pred_mesh = transform_pred_mesh(pred_mesh)
        else :
            gt_mesh = transform_real_mesh(gt_mesh)
            pred_mesh = transform_real_mesh(pred_mesh)

        cd = compute_cd(gt_mesh, pred_mesh, n_points)

        iou = compute_iou(gt_mesh, pred_mesh)

        #auc, _, _ = compute_normals_metrics(gt_mesh, pred_mesh, n_points=n_points, tol=2)

        #print(f"[TIME] metric computation without cadquery: {time.perf_counter()-t_cad:.3f}s on worker pid={os.getpid()}")
    except Exception as e:
        print(f"error for {base_file}: {e}", flush=True)
        pass

    
    finally:
        try:
            if gt_mesh is not None:
                del gt_mesh
            if pred_mesh is not None:
                del pred_mesh
        except:
            pass
    return dict(file_name=base_file, cd=cd, iou=iou, auc=auc)




POOL = None

FORKSERVER_CTX = None


def init_pool(max_workers):
    print("Initializing POOL", flush=True)
    t0 = time.perf_counter()
    global POOL

    ctx = mp.get_context("spawn") 
    if POOL is None:
        POOL = NonDaemonPool(
            processes=max_workers,
            initializer=init_worker,
            context=ctx,
            maxtasksperchild=None,
        )
    print(f"TIME POOL initialized in {time.perf_counter() - t0:.3f} s", flush=True)
    return POOL

def close_pool():
    global POOL
    if POOL is not None:
        POOL.close()
        POOL.join()
        POOL = None




def timed_process_text(arg, timeout=60): 
    """ Supervisor function that *workers* will call. Spawns one child Process for real work, kills it on timeout. """
    ctx = mp.get_context("spawn") 
    parent, child = ctx.Pipe(False)
    p = ctx.Process(target=_run_child, args=(child, arg))

    t_start = time.perf_counter()
    p.start(); child.close()

    if parent.poll(timeout):
        res = parent.recv()
        t0 = time.perf_counter(); p.join(); dt = time.perf_counter() - t0
        t_total = time.perf_counter() - t_start
        print("join_wait", dt, "total_time", t_total)
        return res
    else:
        p.terminate(); p.join()
        t_total = time.perf_counter() - t_start
        print("timeout_total_time", t_total)
        return "__TIMEOUT__"



def _run_child(conn, arg):
    try:
        res = get_metrics_from_single_text(*arg)

        t0 = time.perf_counter()
        conn.send(res)
        t_send = time.perf_counter() - t0
        #print(f"took {t_send} to send the result to parent")
    finally:
        conn.close()
        os._exit(0)


def get_metrics_from_texts(texts, meshes, max_workers= None, normalize="fixed", var_name="r"):
    #t0 = time.perf_counter()
    #print(f"Example of one generated code : {texts[0]}")
    n_points = 8192
    args = [
        (text, gt, n_points, normalize, var_name)
        for text, gt in zip(texts, meshes)
    ]
    async_results = [POOL.apply_async(timed_process_text, args=(arg,)) for arg in args]
    results = []
    for res in async_results:
        output = res.get()
        if output == "__TIMEOUT__" or output == "__CRASH__":
            print(f"[{output}] metrics task computation ERROR, skipping", flush=True)
            results.append(dict(file_name=None, cd=None, iou=None, auc=None))
        else:
            results.append(output)

    #wait = time.perf_counter() - t0 
    #print(f"TIME to get metrics for {len(texts)} samples : {wait}")

    return results


def compute_normals_metrics(gt_mesh, pred_mesh, tol=1, n_points=8192, visualize=False):
    """
    Input : normalized meshes
    computes the cosine similarity between the normals of the predicted mesh and the ground truth mesh.
    -> Done on a subset of points from the mesh point clouds
    Computes the area under the curve (AUC) of the angle distribution between the normals.
    Returns the aoc and mean_cos_sim
    """
    #tol = 0.01 * max(gt_mesh.extents.max(), pred_mesh.extents.max())  # 1% of the mesh extent
    tol = pred_mesh.extents.max() * tol  / 100

    gt_points, gt_face_indexes = trimesh.sample.sample_surface(gt_mesh, n_points)
    pred_points, pred_face_indexes = trimesh.sample.sample_surface(pred_mesh, n_points)

    # normals of sampled points
    gt_normals = gt_mesh.face_normals[gt_face_indexes]
    pred_normals = pred_mesh.face_normals[pred_face_indexes]

    tree = cKDTree(pred_points)
    neighbors = tree.query_ball_point(gt_points, r=tol)
    # get the indices of the neighbors for each ground-truth point

    valid_pred_normals = []
    valid_gt_normals = []
    valid_gt_points = []
    valid_pred_points = []

    for i, idxs in enumerate(neighbors):
        if len(idxs) == 0:
            continue
        gn = gt_normals[i]
        pn_neighbors = pred_normals[idxs] # candidates

        valid_gt_normals.append(gn)
        dots = (pn_neighbors * gn).sum(axis=1)  # (k,)
        best_idx = np.argmax(dots)  # index of the best aligned normal

        valid_pred_normals.append(pn_neighbors[best_idx])  # (3,)

        valid_gt_points.append(gt_points[i])  # (3,)
        valid_pred_points.append(pred_points[idxs[best_idx]])  # (3,)

    if len(valid_pred_normals) == 0:
        return 1.0, 0.0, 100

    valid_gt_normals = np.vstack(valid_gt_normals)
    valid_pred_normals = np.vstack(valid_pred_normals)
    valid_gt_points = np.vstack(valid_gt_points)
    valid_pred_points = np.vstack(valid_pred_points)

    nb_invalid = n_points - len(valid_pred_normals)
    per_invalid = nb_invalid / n_points * 100
    #print(f"Number of points with no neighbors within tol: {nb_invalid} out of {n_points} ({per_invalid:.2f}%)")
    
    
    # compute cosine similarity
    cos_sim = (valid_pred_normals * valid_gt_normals).sum(axis=1)
    cos_sim = np.clip(cos_sim, -1.0, 1.0)
    mean_cos_sim = np.mean(cos_sim)
    
    # distribution of angles between normals
    angles = np.arccos(cos_sim)
    angles = np.sort(angles)

    # add invalid points to the end of the array with max angle (pi)
    angles = np.concatenate((angles, np.full(nb_invalid, np.pi)))

    N = len(angles)
    cdf = np.arange(1, N+1) / N

    from numpy import trapz
    x = np.concatenate(([0.0], angles, [np.pi]))
    y = np.concatenate(([0.0],   cdf,   [1.0]))
    auc_normalized = trapz(y, x) / np.pi  # Normalize by the maximum possible aoc (which is pi)

    #we want to maximize the AUC
    #aoc_normalized = 1 - auc_normalized
    # plot the aoc
    #if aoc_normalized > 0.3:
        #print(f"HIGH aoc: {aoc_normalized:.2f}")
        #plot_aoc(angles, cdf, title='aoc of Normal Angles', aoc_value=aoc_normalized)

    #print(f"AUC {auc_normalized}", flush=True)
    return auc_normalized, mean_cos_sim, per_invalid