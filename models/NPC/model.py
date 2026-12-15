import math


def step(x):
    x = tuple(map(float, x))
    if len(x) != 45 or not all(map(math.isfinite, x)):
        raise ValueError("Check input count and finite values")
    t = [0.0] * 156
    t[0] = x[0]
    t[1] = float(t[0] > 0.0)
    t[2] = 1.0
    t[3] = float((t[1] > 0.5) and (t[2] > 0.5))
    t[4] = t[2] + t[3]
    t[5] = t[1] * t[4]
    t[6] = x[1]
    t[7] = float(t[6] > 0.0)
    t[8] = x[12]
    t[9] = 0.23049683697852186
    t[10] = float(t[8] > t[9])
    t[11] = float(t[10] <= 0.5)
    t[12] = x[18]
    t[13] = -9.817446187643242e-08
    t[14] = float(t[12] > t[13])
    t[15] = t[11] * t[14]
    t[16] = 0.5
    t[17] = float(t[15] > t[16])
    t[18] = x[19]
    t[19] = 0.010453912042398147
    t[20] = float(t[18] > t[19])
    t[21] = float(t[20] <= 0.5)
    t[22] = 0.0
    t[23] = x[22]
    t[24] = t[22] - t[23]
    t[25] = 1e-06
    t[26] = t[22] + t[25]
    t[27] = float(t[24] > t[26])
    t[28] = float(t[27] <= 0.5)
    t[29] = float((t[21] > 0.5) and (t[28] > 0.5))
    t[30] = float((t[17] > 0.5) or (t[29] > 0.5))
    t[31] = float((t[7] > 0.5) and (t[30] > 0.5))
    t[32] = t[2] + t[31]
    t[33] = t[7] * t[32]
    t[34] = x[2]
    t[35] = float(t[34] > 0.0)
    t[36] = x[20]
    t[37] = abs(t[36])
    t[38] = 1.8535864018875968e-07
    t[39] = float(t[37] > t[38])
    t[40] = x[13]
    t[41] = abs(t[40])
    t[42] = 0.24505135983811854
    t[43] = float(t[41] > t[42])
    t[44] = float(t[39] > t[43])
    t[45] = float(t[44] > t[16])
    t[46] = x[15]
    t[47] = x[30]
    t[48] = t[46] - t[47]
    t[49] = t[46] + t[48]
    t[50] = -0.7436299111889012
    t[51] = float(t[49] > t[50])
    t[52] = x[28]
    t[53] = t[40] - t[52]
    t[54] = t[40] + t[53]
    t[55] = abs(t[54])
    t[56] = float(t[55] > t[41])
    t[57] = float((t[51] > 0.5) and (t[56] > 0.5))
    t[58] = float((t[45] > 0.5) or (t[57] > 0.5))
    t[59] = float((t[35] > 0.5) and (t[58] > 0.5))
    t[60] = t[2] + t[59]
    t[61] = t[35] * t[60]
    t[62] = x[3]
    t[63] = float(t[62] > 0.0)
    t[64] = float((t[63] > 0.5) and (t[2] > 0.5))
    t[65] = t[2] + t[64]
    t[66] = t[63] * t[65]
    t[67] = x[21]
    t[68] = abs(t[67])
    t[69] = 3.7181363574760313e-07
    t[70] = float(t[68] > t[69])
    t[71] = float(t[1] <= 0.5)
    t[72] = float((t[70] > 0.5) and (t[71] > 0.5))
    t[73] = x[4]
    t[74] = float(t[73] > 0.0)
    t[75] = float((t[74] > 0.5) and (t[35] > 0.5))
    t[76] = x[11]
    t[77] = x[26]
    t[78] = t[76] - t[77]
    t[79] = t[76] + t[78]
    t[80] = abs(t[79])
    t[81] = abs(t[76])
    t[82] = float(t[80] > t[81])
    t[83] = float((t[75] > 0.5) and (t[82] > 0.5))
    t[84] = float((t[72] > 0.5) or (t[83] > 0.5))
    t[85] = x[16]
    t[86] = 0.38153012288835064
    t[87] = float(t[85] > t[86])
    t[88] = float((t[87] > 0.5) and (t[63] > 0.5))
    t[89] = float((t[84] > 0.5) or (t[88] > 0.5))
    t[90] = x[33]
    t[91] = t[12] - t[90]
    t[92] = t[12] + t[91]
    t[93] = t[22] - t[92]
    t[94] = float(t[93] > t[26])
    t[95] = float(t[94] <= 0.5)
    t[96] = float((t[89] > 0.5) and (t[95] > 0.5))
    t[97] = float(t[85] < 0.0)
    t[98] = float(t[23] > 0.0)
    t[99] = float((t[97] > 0.5) and (t[98] > 0.5))
    t[100] = float((t[96] > 0.5) or (t[99] > 0.5))
    t[101] = x[27]
    t[102] = t[8] - t[101]
    t[103] = 0.36313187287250914
    t[104] = float(t[102] > t[103])
    t[105] = float((t[63] > 0.5) and (t[104] > 0.5))
    t[106] = float((t[100] > 0.5) or (t[105] > 0.5))
    t[107] = abs(t[23])
    t[108] = 3.9252532078113505e-07
    t[109] = float(t[107] > t[108])
    t[110] = float(t[63] <= 0.5)
    t[111] = float((t[109] > 0.5) and (t[110] > 0.5))
    t[112] = x[8]
    t[113] = x[23]
    t[114] = t[112] - t[113]
    t[115] = t[112] + t[114]
    t[116] = t[22] - t[115]
    t[117] = float(t[116] > t[26])
    t[118] = float((t[117] > 0.5) and (t[7] > 0.5))
    t[119] = float(t[53] < 0.0)
    t[120] = float(t[119] <= 0.5)
    t[121] = float((t[118] > 0.5) and (t[120] > 0.5))
    t[122] = x[14]
    t[123] = x[29]
    t[124] = t[122] - t[123]
    t[125] = t[122] + t[124]
    t[126] = abs(t[125])
    t[127] = abs(t[122])
    t[128] = float(t[126] > t[127])
    t[129] = float((t[121] > 0.5) and (t[128] > 0.5))
    t[130] = float((t[111] > 0.5) or (t[129] > 0.5))
    t[131] = x[31]
    t[132] = t[85] - t[131]
    t[133] = t[85] + t[132]
    t[134] = abs(t[133])
    t[135] = 2.139883523845514e-07
    t[136] = float(t[134] > t[135])
    t[137] = float(t[136] <= 0.5)
    t[138] = float(t[133] < 0.0)
    t[139] = float((t[137] > 0.5) and (t[138] > 0.5))
    t[140] = float((t[130] > 0.5) or (t[139] > 0.5))
    t[141] = x[37]
    t[142] = t[23] - t[141]
    t[143] = t[23] + t[142]
    t[144] = t[23] * t[143]
    t[145] = float(t[144] < 0.0)
    t[146] = abs(t[143])
    t[147] = float(t[146] > t[25])
    t[148] = float((t[145] > 0.5) and (t[147] > 0.5))
    t[149] = t[76] * t[79]
    t[150] = float(t[149] < 0.0)
    t[151] = float(t[80] > t[22])
    t[152] = float((t[150] > 0.5) and (t[151] > 0.5))
    t[153] = float(t[152] <= 0.5)
    t[154] = float((t[148] > 0.5) and (t[153] > 0.5))
    t[155] = float((t[140] > 0.5) or (t[154] > 0.5))
    s = [t[5], t[33], t[61], t[66], t[106], t[155]]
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
