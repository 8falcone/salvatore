"""Conversion d'un arbre OMECO (NestedEinsum) en chemin SSA et utilitaires d'étiquettes."""
import omeco


def relabel(inputs, output, size_dict):
    """Étiquettes quelconques vers entiers, pour OMECO."""
    m = {}
    for t in list(inputs) + [output]:
        for l in t:
            if l not in m:
                m[l] = len(m)
    ixs = [[m[l] for l in t] for t in inputs]
    out = [m[l] for l in output]
    sizes = {m[l]: int(s) for l, s in size_dict.items() if l in m}
    return ixs, out, sizes


def tree_to_ssa(tree, n):
    """Parcours post-ordre de to_dict ; feuille = tensor_index, noeud = args binaires."""
    path = []
    nxt = [n]

    def rec(d):
        if "tensor_index" in d:
            return d["tensor_index"]
        ch = [rec(a) for a in d["args"]]
        if len(ch) == 1:
            return ch[0]
        # noeud a plus de 2 enfants : contraction en chaine, signalee par l'appelant si besoin
        cur = ch[0]
        for c in ch[1:]:
            path.append((cur, c))
            cur = nxt[0]
            nxt[0] += 1
        return cur

    rec(tree.to_dict())
    return [list(p) for p in path]
