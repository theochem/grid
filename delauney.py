import numpy as np

class delauney:
    def __init__(self):
        pass
    def __call__(self, points, atcoords, atnums, indices):
        return self.computeWeights(points, atcoords, atnums, indices)
    @staticmethod
    def ssf(x,u = 8):
        ### u can be changed
        x = np.clip(x, -1.0, 1.0)
        a = (1.0 + x) ** u
        b = (1.0 - x) ** u
        return a / (a + b)
    def eta(r,r_A,r_B):
        # calculate eliptical coordinates
        # |r_A - r| - |r_B - r| for point r with pair(A, B) nucleus
        rA_dist = np.linalg.norm(r_A - r, axis=-1)
        rB_dist = np.linalg.norm(r_B - r, axis=-1)
        atomic_dist = np.linalg.norm(r_A - r_B)
        return (rA_dist - rB_dist) / atomic_dist
    @staticmethod
    def Del(atcoords):
        """
        - atcoords provides the position of the nuclei as an nparray (N,3)
        - returns a list of each nucleus's delaunay neighbours (using scipy.spatial.Delaunay)
        """
        # start and end of all the neighbours that belongs to item i, and all the neighbours Delaunay returns
        indptr, indices = Delaunay(atcoords).vertex_neighbor_vertices

        neighbors = []
        for i in range(len(atcoords)):
            start = indptr[i]
            end = indptr[i + 1]
            neighbors_of_i = []
            for j in indices[start:end]:
                neighbors_of_i.append(int(j))
            neighbors.append(sorted(neighbors_of_i))

        return neighbors
    @staticmethod
    def kap(r, k, atcoords, D):
        """
        Walking Algorithm:
        - returns index of closest nucleus to r
        - r is an nparray (3,) that contains coordinates of the grid point
        - k is starting guess for closest nucleus
        - atcoords provides the position of the nuclei as an nparray (N,3)
        - D is the list of Delauney neighbors for each nucleus

        """
        #distance from r to k
        d_k = np.linalg.norm(r - atcoords[k])
        while True:
            #find the Delauney neighbor of k that is closest to r
            nghbrs = D[k]
            #for single atoms
            if len(nghbrs) == 0:
                return k
            d = np.linalg.norm(atcoords[nghbrs] - r, axis =-1)
            j = np.argmin(d)
            #if the neighbor is closer switch to it and continue loop
            if d[j] < d_k:
                k, d_k = nghbrs[j], d[j]
            #no closer neighbor return k
            else:
                return k
    def computeWeights(self, points, atcoords, atnums, indices):
        """
        - points is an nparray (N,3) that contains all molecular grid points
        - atcoords provides the position of the nuclei as an nparray (N,3)
        example: atcoords = [
        [x0,y0,z0],
        [x1,y1,z1],...]
        - indices indicates which grid points belong to which atom. 
        For example, if indices = [0,100,220,300], then 
            atom 0: points[0:100]
            atom 1: points[100:200]
            atome 2: points[200:300]
        -Function will return the array W in shape of (N,)
            ex: W = [w0,w1,w2] - provides the weight for each grid point
        """
        D = self.Del(atcoords) #replace parameters with whatever is necessary
        k_vals = self.kap(atcoords, points)
        W = np.zeros(len(points))
        for i in range(len(atcoords)):
            for j in range(indices[i], indices[i+1]):
                ##line 16
                r = points[j] # coordinates of grid point j
                k = k_vals[j] # nearest nucleus to point
                Dk = [k] + list(D[k]) # nearest nucleus and delauney neighbors
                """if i is either nearest neighbor or delauney neighbor
                    for l in k and it's neighbors
                        initialize C = 1
                        for neighbors of l
                            x = eta()
                            S = ssf of x
                            C = C*S
                W = C/Sum of C?"""
                if i not in Dk:
                    continue
                C = {}
                for l in Dk:
                    C[l] = 1.0
                    for n in D[l]:
                        x = self.eta(r, atcoords[l], atcoords[n])
                        C[l] *= self.ssf(x)
                W[j] = C[i] / sum(C.values())
        return W

