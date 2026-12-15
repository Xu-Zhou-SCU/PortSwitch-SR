import math


def step(x):
    x = tuple(map(float, x))
    if len(x) != 49 or not all(map(math.isfinite, x)):
        raise ValueError("Check input count and finite values")
    t = [0.0] * 60
    t[0] = x[0]
    t[1] = float(t[0] > 0.0)
    t[2] = 1.0
    t[3] = float((t[1] > 0.5) and (t[2] > 0.5))
    t[4] = t[2] + t[3]
    t[5] = t[1] * t[4]
    t[6] = x[1]
    t[7] = float(t[6] > 0.0)
    t[8] = x[12]
    t[9] = -0.00016496540833436712
    t[10] = float(t[8] > t[9])
    t[11] = float((t[7] > 0.5) and (t[10] > 0.5))
    t[12] = t[2] + t[11]
    t[13] = t[7] * t[12]
    t[14] = x[2]
    t[15] = float(t[14] > 0.0)
    t[16] = x[22]
    t[17] = x[37]
    t[18] = t[16] - t[17]
    t[19] = -0.0002478520297554182
    t[20] = float(t[18] > t[19])
    t[21] = float((t[15] > 0.5) and (t[20] > 0.5))
    t[22] = t[2] + t[21]
    t[23] = t[15] * t[22]
    t[24] = x[3]
    t[25] = float(t[24] > 0.0)
    t[26] = float((t[25] > 0.5) and (t[2] > 0.5))
    t[27] = t[2] + t[26]
    t[28] = t[25] * t[27]
    t[29] = x[4]
    t[30] = float(t[29] > 0.0)
    t[31] = x[16]
    t[32] = abs(t[31])
    t[33] = 0.009458661068698443
    t[34] = float(t[32] > t[33])
    t[35] = x[25]
    t[36] = abs(t[35])
    t[37] = 4.436971582872792e-07
    t[38] = float(t[36] > t[37])
    t[39] = float((t[34] > 0.5) and (t[38] > 0.5))
    t[40] = float(t[39] <= 0.5)
    t[41] = 0.5
    t[42] = float(t[40] > t[41])
    t[43] = float((t[30] > 0.5) and (t[42] > 0.5))
    t[44] = t[2] + t[43]
    t[45] = t[30] * t[44]
    t[46] = x[5]
    t[47] = float(t[46] > 0.0)
    t[48] = x[26]
    t[49] = abs(t[48])
    t[50] = 4.154820881052592e-07
    t[51] = float(t[49] > t[50])
    t[52] = -0.00043384503919028603
    t[53] = float(t[8] > t[52])
    t[54] = float(t[51] > t[53])
    t[55] = float(t[54] <= 0.5)
    t[56] = float(t[55] > t[41])
    t[57] = float((t[47] > 0.5) and (t[56] > 0.5))
    t[58] = t[2] + t[57]
    t[59] = t[47] * t[58]
    s = [t[5], t[13], t[23], t[28], t[45], t[59]]
    if not all(v in (0, 1, 2) for v in s):
        raise ValueError("Invalid output state")
    return list(map(int, s))


def resistance(s, table):
    if len(s) != 6 or len(s) != len(table):
        raise ValueError("Expected a state and a resistance row per channel")
    r = []
    for v, row in zip(s, table):
        if v not in (0, 1, 2) or len(row) != 3:
            raise ValueError("Invalid state or resistance row")
        value = float(row[int(v)])
        if not math.isfinite(value) or value < 0:
            raise ValueError("Invalid resistance")
        r.append(value)
    return r
