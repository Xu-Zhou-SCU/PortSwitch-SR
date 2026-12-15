import math


def step(x):
    x = tuple(map(float, x))
    if len(x) != 35 or not all(map(math.isfinite, x)):
        raise ValueError("Check input count and finite values")
    t = [0.0] * 204
    t[0] = x[0]
    t[1] = float(t[0] > 0.0)
    t[2] = x[15]
    t[3] = t[1] - t[2]
    t[4] = float(t[3] > 0.0)
    t[5] = 0.5
    t[6] = float(t[4] > t[5])
    t[7] = x[1]
    t[8] = float(t[7] > 0.0)
    t[9] = float(t[8] <= 0.5)
    t[10] = float((t[6] > 0.5) and (t[9] > 0.5))
    t[11] = abs(t[2])
    t[12] = 0.00020472972888453
    t[13] = float(t[11] > t[12])
    t[14] = t[13] + t[0]
    t[15] = float(t[14] > t[5])
    t[16] = float(t[15] <= 0.5)
    t[17] = x[18]
    t[18] = abs(t[17])
    t[19] = 0.004559912892277792
    t[20] = float(t[18] > t[19])
    t[21] = float(t[20] <= 0.5)
    t[22] = float((t[16] > 0.5) and (t[21] > 0.5))
    t[23] = float(t[22] <= 0.5)
    t[24] = float((t[10] > 0.5) and (t[23] > 0.5))
    t[25] = x[26]
    t[26] = t[2] - t[25]
    t[27] = t[2] + t[26]
    t[28] = t[2] * t[27]
    t[29] = float(t[28] < 0.0)
    t[30] = abs(t[27])
    t[31] = 1e-06
    t[32] = float(t[30] > t[31])
    t[33] = float((t[29] > 0.5) and (t[32] > 0.5))
    t[34] = x[11]
    t[35] = x[22]
    t[36] = t[34] - t[35]
    t[37] = t[34] + t[36]
    t[38] = float(t[37] < 0.0)
    t[39] = float((t[33] > 0.5) and (t[38] > 0.5))
    t[40] = float(t[39] <= 0.5)
    t[41] = float((t[24] > 0.5) and (t[40] > 0.5))
    t[42] = 1.0
    t[43] = float((t[1] > 0.5) and (t[42] > 0.5))
    t[44] = t[42] + t[43]
    t[45] = t[41] * t[44]
    t[46] = x[16]
    t[47] = x[27]
    t[48] = t[46] - t[47]
    t[49] = t[46] + t[48]
    t[50] = 0.0
    t[51] = t[50] + t[31]
    t[52] = float(t[49] > t[51])
    t[53] = x[14]
    t[54] = 0.026117011127549654
    t[55] = float(t[53] > t[54])
    t[56] = t[55] - t[50]
    t[57] = t[52] - t[56]
    t[58] = t[8] - t[57]
    t[59] = float(t[58] > t[5])
    t[60] = float(t[1] <= 0.5)
    t[61] = float((t[59] > 0.5) and (t[60] > 0.5))
    t[62] = t[50] - t[26]
    t[63] = float(t[62] > t[51])
    t[64] = abs(t[49])
    t[65] = 0.00016784665901964949
    t[66] = float(t[64] > t[65])
    t[67] = float(t[66] <= 0.5)
    t[68] = float((t[63] > 0.5) and (t[67] > 0.5))
    t[69] = float(t[68] <= 0.5)
    t[70] = float((t[61] > 0.5) and (t[69] > 0.5))
    t[71] = float((t[70] > 0.5) or (t[8] > 0.5))
    t[72] = float((t[8] > 0.5) and (t[42] > 0.5))
    t[73] = t[42] + t[72]
    t[74] = t[71] * t[73]
    t[75] = x[2]
    t[76] = x[8]
    t[77] = x[19]
    t[78] = t[76] - t[77]
    t[79] = t[76] + t[78]
    t[80] = t[50] - t[79]
    t[81] = float(t[80] > t[51])
    t[82] = 0.4660069912654782
    t[83] = t[81] + t[82]
    t[84] = t[75] + t[83]
    t[85] = float(t[84] > t[5])
    t[86] = x[34]
    t[87] = float(t[53] > t[86])
    t[88] = float(t[87] <= 0.5)
    t[89] = x[13]
    t[90] = float(t[89] > t[86])
    t[91] = float(t[90] <= 0.5)
    t[92] = float((t[88] > 0.5) and (t[91] > 0.5))
    t[93] = float(t[92] <= 0.5)
    t[94] = float((t[85] > 0.5) and (t[93] > 0.5))
    t[95] = float((t[94] > 0.5) or (t[8] > 0.5))
    t[96] = float((t[95] > 0.5) and (t[60] > 0.5))
    t[97] = x[17]
    t[98] = x[28]
    t[99] = t[97] - t[98]
    t[100] = t[97] + t[99]
    t[101] = abs(t[100])
    t[102] = abs(t[97])
    t[103] = float(t[101] > t[102])
    t[104] = x[24]
    t[105] = t[89] - t[104]
    t[106] = t[89] + t[105]
    t[107] = abs(t[106])
    t[108] = abs(t[89])
    t[109] = float(t[107] > t[108])
    t[110] = float(t[109] <= 0.5)
    t[111] = float((t[103] > 0.5) and (t[110] > 0.5))
    t[112] = x[12]
    t[113] = x[23]
    t[114] = t[112] - t[113]
    t[115] = t[112] + t[114]
    t[116] = t[112] * t[115]
    t[117] = float(t[116] < 0.0)
    t[118] = abs(t[115])
    t[119] = float(t[118] > t[50])
    t[120] = float((t[117] > 0.5) and (t[119] > 0.5))
    t[121] = float(t[120] <= 0.5)
    t[122] = float((t[111] > 0.5) and (t[121] > 0.5))
    t[123] = float(t[122] <= 0.5)
    t[124] = float((t[96] > 0.5) and (t[123] > 0.5))
    t[125] = 5.24802618106066e-08
    t[126] = float(t[18] > t[125])
    t[127] = float(t[126] <= 0.5)
    t[128] = -4.8053695411687156e-08
    t[129] = float(t[99] > t[128])
    t[130] = float(t[129] <= 0.5)
    t[131] = float((t[127] > 0.5) and (t[130] > 0.5))
    t[132] = float(t[131] <= 0.5)
    t[133] = float((t[124] > 0.5) and (t[132] > 0.5))
    t[134] = float(t[75] > 0.0)
    t[135] = 3.608819222345854e-21
    t[136] = float(t[76] > t[135])
    t[137] = float(t[136] <= 0.5)
    t[138] = x[29]
    t[139] = t[17] - t[138]
    t[140] = t[17] + t[139]
    t[141] = t[17] * t[140]
    t[142] = float(t[141] < 0.0)
    t[143] = abs(t[140])
    t[144] = float(t[143] > t[31])
    t[145] = float((t[142] > 0.5) and (t[144] > 0.5))
    t[146] = float((t[145] > 0.5) and (t[121] > 0.5))
    t[147] = 2.3630747775629177e-07
    t[148] = float(t[64] > t[147])
    t[149] = float((t[146] > 0.5) and (t[148] > 0.5))
    t[150] = float(t[149] <= 0.5)
    t[151] = float((t[137] > 0.5) and (t[150] > 0.5))
    t[152] = float((t[134] > 0.5) and (t[151] > 0.5))
    t[153] = t[42] + t[152]
    t[154] = t[133] * t[153]
    t[155] = t[50] - t[46]
    t[156] = float(t[155] > t[51])
    t[157] = float((t[9] > 0.5) or (t[156] > 0.5))
    t[158] = float(t[157] < 0.0)
    t[159] = float(t[53] > t[158])
    t[160] = 5.33502339175339e-07
    t[161] = float(t[46] > t[160])
    t[162] = float(t[90] > t[161])
    t[163] = 1.1201285862648748e-08
    t[164] = float(t[79] > t[163])
    t[165] = float((t[162] > 0.5) or (t[164] > 0.5))
    t[166] = float((t[159] > 0.5) or (t[165] > 0.5))
    t[167] = t[50] - t[53]
    t[168] = float(t[167] > t[86])
    t[169] = t[166] + t[168]
    t[170] = t[8] + t[168]
    t[171] = float(t[169] > t[170])
    t[172] = abs(t[171])
    t[173] = float(t[172] > t[5])
    t[174] = float((t[91] > 0.5) and (t[88] > 0.5))
    t[175] = x[3]
    t[176] = float((t[157] > 0.5) or (t[175] > 0.5))
    t[177] = 1.1201285873939459e-08
    t[178] = float(t[76] > t[177])
    t[179] = t[176] * t[178]
    t[180] = float((t[175] > 0.5) or (t[179] > 0.5))
    t[181] = float(t[180] > t[5])
    t[182] = float((t[174] > 0.5) and (t[181] > 0.5))
    t[183] = float(t[182] <= 0.5)
    t[184] = float((t[173] > 0.5) and (t[183] > 0.5))
    t[185] = float((t[134] > 0.5) and (t[90] > 0.5))
    t[186] = float((t[184] > 0.5) or (t[185] > 0.5))
    t[187] = float(t[111] <= 0.5)
    t[188] = float((t[186] > 0.5) and (t[187] > 0.5))
    t[189] = -3.6794580322027993e-14
    t[190] = float(t[140] > t[189])
    t[191] = float((t[185] > 0.5) and (t[190] > 0.5))
    t[192] = 4.74751897137915e-06
    t[193] = float(t[36] > t[192])
    t[194] = float(t[193] <= 0.5)
    t[195] = float((t[191] > 0.5) and (t[194] > 0.5))
    t[196] = float(t[195] <= 0.5)
    t[197] = float((t[188] > 0.5) and (t[196] > 0.5))
    t[198] = float((t[197] > 0.5) or (t[1] > 0.5))
    t[199] = float(t[175] > 0.0)
    t[200] = float((t[136] > 0.5) or (t[149] > 0.5))
    t[201] = float((t[199] > 0.5) and (t[200] > 0.5))
    t[202] = t[42] + t[201]
    t[203] = t[198] * t[202]
    s = [t[45], t[74], t[154], t[203]]
    if not all(v in (0, 1, 2) for v in s):
        raise ValueError("Invalid output state")
    return list(map(int, s))


def resistance(s, table):
    if len(s) != 4 or len(s) != len(table):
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
