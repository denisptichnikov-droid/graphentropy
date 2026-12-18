"""Geometry of a hidden-state sample. Row normalization removes global radial information.

An unweighted, simple union-kNN graph uses Euclidean distances on unit vectors.
Exact Ollivier--Ricci transport uses laziness 1/2 on this graph. The accelerated
solver is specific to one lazy step and unit edges. No learned parameters.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_flow, connected_components
from scipy.spatial.distance import cdist


def _transport_curvature(A, two, u, v, deg):
    """Solve all W1 edge problems in one disjoint integral flow.

    Orient each edge so a=deg(u)<=b=deg(v). Work in units of 1/(2ab).
    Cancel common mass. Remaining sources are u, its exclusive neighbors L,
    and common neighbors C, with supplies a(b-1), b, and b-a respectively.
    Sinks are v and its exclusive neighbors R with demands b(a-1) and a.
    Baseline sends L,C to v and u to R, then u to v. A unit from x in L,C
    to y in R, paired with a unit from u to v, saves d(x,v)+1-d(x,y).
    The baseline can support *any* capacitated matching between L,C and R.

    Savings are 0,1,2. Maximum weighted bipartite b-matching is dual to an
    integral cover p_x+q_y>=saving, cost sum(capacity*potential). Replace each
    endpoint by two ordered copies with the same capacity and join copies
    (i,j) when i+j-1<=saving (1-based). A minimum cover can select a prefix
    of copies at each vertex because their neighborhoods are nested. Its
    prefix lengths solve the dual exactly, so ordinary max flow on the
    expanded bipartite graph gives the exact savings. All edge problems share
    only source and sink. Summing source flows per problem recovers each cost.
    """
    flip = deg[u] > deg[v]
    u, v = np.where(flip,v,u), np.where(flip,u,v)
    a, b = deg[u], deg[v]
    t = two[u,v]
    baseline = a*(b-1) + 2*b*(a-1-t) + (b-a)*t + a*(b-1-t)
    k = int(deg.max())
    # Neighbors are zero-padded. Masks exclude padding and the two endpoints.
    nbr = np.zeros((len(deg),k),dtype=np.int32)
    nbr[np.arange(k) < deg[:,None]] = np.nonzero(A)[1]
    x, y = nbr[u], nbr[v]
    shared = A[v[:,None],x]
    cap = b[:,None] - a[:,None]*shared
    lx = (np.arange(k) < a[:,None]) & (x != v[:,None]) & (cap > 0)
    ry = (np.arange(k) < b[:,None]) & (y != u[:,None]) & ~A[u[:,None],y]
    allowed = lx[:,:,None] & ry[:,None,:]
    j1 = A[x[:,:,None],y[:,None,:]]
    j2 = two[x[:,:,None],y[:,None,:]] > 0
    e, i, j = np.nonzero(allowed & (j1 | (j2 & ~shared[:,:,None])))
    double = j1[e,i,j] & ~shared[e,i]
    if len(e)==0:
        return 1.-baseline/(2.*a*b)
    # First copy -> first copy on every positive-saving arc. The two
    # off-diagonal arcs additionally appear for saving two.
    l = e*k+i
    r = e*k+j
    left = np.r_[l*2, l[double]*2, l[double]*2+1]
    right = np.r_[r*2, r[double]*2+1, r[double]*2]
    li, left_id = np.unique(left,return_inverse=True)
    ri, right_id = np.unique(right,return_inverse=True)
    source = 0
    sink = 1+len(li)+len(ri)
    tail = np.r_[np.zeros(len(li),dtype=int),1+left_id,1+len(li)+np.arange(len(ri))]
    head = np.r_[1+np.arange(len(li)),1+len(li)+right_id,np.full(len(ri),sink)]
    weights = np.r_[cap.ravel()[li//2],np.full(len(left),k),a[ri//(2*k)]]
    graph = csr_matrix((weights,(tail,head)),shape=(sink+1,sink+1),dtype=np.int32)
    sol = maximum_flow(graph,source,sink)
    row = sol.flow.getrow(0)
    savings = np.bincount(li[row.indices-1]//(2*k), weights=row.data,minlength=len(u))
    return 1.-(baseline-savings)/(2.*a*b)


def ollivier(A):
    """Return edge endpoint arrays and their Ollivier--Ricci curvatures."""
    A = np.asarray(A,dtype=bool)
    if A.ndim != 2 or A.shape[0]!=A.shape[1] or not np.array_equal(A,A.T) or A.diagonal().any():
        raise ValueError('A must represent a simple undirected graph')
    u,v = np.nonzero(np.triu(A,1))
    if not len(u):
        return u,v,np.empty(0)
    two = A.astype(np.int32) @ A.astype(np.int32)
    return u,v,_transport_curvature(A,two,u,v,A.sum(1))


def _unit_sample(X,k):
    x = np.asarray(X,dtype=float)
    if x.ndim!=2 or len(x)<=k or k<3 or x.shape[1]<3 or not np.isfinite(x).all():
        raise ValueError('Need N>k>=3, width>=3 and finite activations')
    radii = np.linalg.norm(x,axis=1)
    if np.any(radii==0):
        raise ValueError('Zero activations do not define unit vectors')
    x = x/radii[:,None]
    d = cdist(x,x,'sqeuclidean')
    np.fill_diagonal(d,np.inf)
    near = np.argsort(d,axis=1,kind='stable')[:,:k]
    A = np.zeros_like(d,dtype=bool)
    A[np.arange(len(x))[:,None],near] = True
    return x,A|A.T,near


def _pr(s2):
    return s2.sum(axis=-1)**2/np.maximum((s2*s2).sum(axis=-1),1e-200)


def measure(X,k=6):
    """Global centered PCA and local PCA on each point plus its k directed neighbors.

    Alignment averages tr(P_i P_j)/3 for 3D PCA projectors along union edges.
    Degenerate clouds use zero singular directions with zero weight, rather
    than arbitrary bases. The triangle-augmented Forman score is 4-du-dv+3t.
    """
    x,A,near = _unit_sample(X,k)
    n = len(x)
    u,v = np.nonzero(np.triu(A,1))
    degree = A.sum(1)
    adj = A.astype(np.int32)
    two = adj@adj
    orc = _transport_curvature(A,two,u,v,degree)
    fa = 4-degree[u]-degree[v]+3*two[u,v]
    cl = (A*two).sum(1)/(degree*(degree-1))
    s2 = np.linalg.svd(x-x.mean(0),compute_uv=False)**2
    p90 = np.count_nonzero(s2.cumsum()<.9*s2.sum())+1 if s2.sum()>1.e-24 else 0
    p = x[np.column_stack((np.arange(n),near))]
    _,s,Vh = np.linalg.svd(p-p.mean(1,keepdims=True),full_matrices=False)
    # Identical local patches arise at the embedding layer. Clear the
    # spurious rank from numerical centering error on these constant rows.
    s = np.where(s>np.maximum(s[:,:1]*1.e-10,1.e-12),s,0.)
    dirs = Vh[:,:3]*(s[:,:3,None]>0)
    alignment = ((dirs[u] @ dirs[v].transpose(0,2,1))**2).sum((1,2))/3
    return dict(or_mean=float(orc.mean()),or_std=float(orc.std()),or_neg=float((orc<-1.e-12).mean()),
                forman=float(fa.mean()),clustering=float(cl.mean()),degree_cv=float(degree.std()/degree.mean()),
                components=float(connected_components(csr_matrix(A),directed=False,return_labels=False)),
                pr=float(_pr(s2)) if p90 else 0.,pca90=float(p90),
                local_pr=float(_pr(s*s).mean()),local_alignment=float(alignment.mean()))


def sanity(seed=2026,n=112,d=48,k=6):
    """Linear 3D support, round S^3 in a random 4D subspace, isotropic Gaussian.

    Normalization maps the first and third controls to S^2 and S^(d-1).
    These controls probe linear support and tangent alignment, not absolute
    intrinsic curvature of a plane after projection to the unit sphere.
    """
    rng = np.random.default_rng(seed)
    q = np.linalg.qr(rng.normal(size=(d,4)))[0]
    flat = rng.normal(size=(n,3)) @ q[:,:3].T
    Y = rng.normal(size=(n,4))
    sphere = (Y/np.linalg.norm(Y,axis=1,keepdims=True)) @ q.T
    normal = rng.normal(size=(n,d))
    return {name:measure(v,k) for name,v in [('linear3',flat),('sphere3',sphere),('gaussian',normal)]}
