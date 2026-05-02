import numpy as np
from itertools import combinations

def syndrome(r, H):
    s = (np.matmul(H, r.T)) % 2
    return s


lookup_table = dict()

def syndrome_decoder(r, H):
    s = syndrome(r, H)
    h = tuple(map(tuple, H.tolist()))
    par_dict = lookup_table.get(h, None)
    S = tuple(s.tolist())
    if par_dict is None:
        return None
    return par_dict.get(S)
    

def createLookUp(H, t):
    n = H.shape[1]
    h = tuple(map(tuple, H.tolist()))
    par_dict = dict()
    for correction in range(1, t + 1):
        for perterbations in combinations(range(n), correction):
            r = np.zeros(n, dtype=int)
            e = np.zeros(n, dtype=int)
            e[list(perterbations)] = 1
            r[list(perterbations)] = 1
            s = syndrome(r, H)
            if np.array_equal((e @ H.T) % 2, s):
                #print("Received message:", r,"Syndrome:", s, "Predicted Error:", e)
                S = tuple(s.tolist())
                E = tuple(e.tolist())
                par_dict.update({S: E})
    S = tuple(np.zeros(n, dtype=int).tolist())
    E = tuple(np.zeros(n, dtype=int).tolist())
    par_dict.update({S:E})
    lookup_table.update({h: par_dict})



def validateLookup(G, H, t):
    n = H.shape[1]
    d = G.shape[0]
    print("D", d)
    print(H.shape)
    print(G.shape)
    corr = 0
    err = 0
    for correction in range(1, t + 1):
        for perterbations in combinations(range(d), correction):
            data = np.zeros(d, dtype=int)
            data[list(perterbations)] = 1
            print("Data", data)
            m = np.matmul(data, G) % 2
            for weight in range(1, t + 1):
                for positions in combinations(range(n), weight):
                    e = np.zeros(n, dtype=int)
                    e[list(positions)] = 1
                    r = ((m + e) % 2).astype(int)
                    print("Pred Syndrome:", np.matmul(r, H.T)%2, "True Syndrome:", np.matmul(e, H.T)%2, "True Message Syndrome", np.matmul(m,H.T)%2)
                    s = syndrome(r, H)
                    calc_e = syndrome_decoder(r, H)
                    if (calc_e == None):
                        err += 1
                        #print(tuple(s.tolist()))
                        continue
                    print("Original Message:",m, "Original Error:", e,"Received Message", r)
                    calc_m = (r + calc_e) % 2
                    print("Syndrome:", s,"Predicted Error:", calc_e,"Predicted Message", calc_m)
                    if np.array_equal(calc_m, m):
                        corr += 1
                    else:
                        err += 1
    print("This got", corr, "out of", corr+err, "correct!")
    print("That is a", (corr/(corr+err)), "success rate!")                    

H = np.array([
    [1,1,1,1,0,0,0],
    [1,1,0,0,1,1,0],
    [1,0,1,0,1,0,1]
])

G= np.array([
    [1, 0, 0, 1, 0, 1, 1],
    [0, 1, 0, 1, 0, 1, 0],
    [0, 0, 1, 1, 0, 0, 1],
    [0, 0, 0, 0, 1, 1, 1]
])

createLookUp(H, 1)
h = tuple(map(tuple, H.tolist()))
print("Lookup Table", lookup_table.get(h))
validateLookup(G, H, 1)
"""validateLookup(G, H, 1)

A = np.array([
    [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
    [1, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0],
    [1, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1],
    [1, 0, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1],
    [1, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0],
    [1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 1],
    [1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1],
    [1, 0, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1],
    [1, 0, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0],
    [1, 0, 1, 0, 1, 1, 0, 1, 1, 1, 0, 0],
    [1, 1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0],
    [1, 0, 1, 1, 0, 1, 1, 1, 0, 0, 0, 1],
])

I_a = np.identity(12)
G_golay = np.hstack((A, I_a))

I_b = np.identity(G_golay.shape[1]-G_golay.shape[0])

H_golay = np.hstack((A.T, I_b))

createLookUp(H_golay, 3)
validateLookup(G_golay, H_golay, 3)"""
