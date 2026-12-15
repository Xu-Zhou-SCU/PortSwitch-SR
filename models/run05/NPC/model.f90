module portswitch_model
  use iso_c_binding
  use ieee_arithmetic, only: ieee_is_finite
  implicit none
contains
  integer(c_int) function step(x,s) bind(C,name="step")
    real(c_double), intent(in) :: x(45)
    integer(c_int), intent(out) :: s(6)
    real(c_double) :: t(220)
    step = 1
    if (.not. all(ieee_is_finite(x))) return
    t(1) = x(1)
    t(2) = merge(1.0_c_double, 0.0_c_double, t(1) > 0.0)
    t(3) = x(2)
    t(4) = merge(1.0_c_double, 0.0_c_double, t(3) > 0.0)
    t(5) = x(6)
    t(6) = merge(1.0_c_double, 0.0_c_double, t(5) > 0.0)
    t(7) = merge(1.0_c_double, 0.0_c_double, t(6) <= 0.5)
    t(8) = merge(1.0_c_double, 0.0_c_double, (t(4) > 0.5) .and. (t(7) > 0.5))
    t(9) = x(12)
    t(10) = 0.2706688840592637_c_double
    t(11) = merge(1.0_c_double, 0.0_c_double, t(9) > t(10))
    t(12) = 0.29970761696338993_c_double
    t(13) = merge(1.0_c_double, 0.0_c_double, t(9) > t(12))
    t(14) = merge(1.0_c_double, 0.0_c_double, t(13) <= 0.5)
    t(15) = merge(1.0_c_double, 0.0_c_double, (t(11) > 0.5) .and. (t(14) > 0.5))
    t(16) = merge(1.0_c_double, 0.0_c_double, (t(8) > 0.5) .and. (t(15) > 0.5))
    t(17) = merge(1.0_c_double, 0.0_c_double, (t(2) > 0.5) .or. (t(16) > 0.5))
    t(18) = 1.0_c_double
    t(19) = merge(1.0_c_double, 0.0_c_double, (t(2) > 0.5) .and. (t(18) > 0.5))
    t(20) = t(18) + t(19)
    t(21) = t(17) * t(20)
    t(22) = x(13)
    t(23) = 0.23049683697852186_c_double
    t(24) = merge(1.0_c_double, 0.0_c_double, t(22) > t(23))
    t(25) = merge(1.0_c_double, 0.0_c_double, t(24) <= 0.5)
    t(26) = x(19)
    t(27) = -9.817446187643242e-08_c_double
    t(28) = merge(1.0_c_double, 0.0_c_double, t(26) > t(27))
    t(29) = t(25) * t(28)
    t(30) = 0.5_c_double
    t(31) = merge(1.0_c_double, 0.0_c_double, t(29) > t(30))
    t(32) = x(20)
    t(33) = 0.010453912042398147_c_double
    t(34) = merge(1.0_c_double, 0.0_c_double, t(32) > t(33))
    t(35) = merge(1.0_c_double, 0.0_c_double, t(34) <= 0.5)
    t(36) = 0.0_c_double
    t(37) = x(23)
    t(38) = t(36) - t(37)
    t(39) = 1e-06_c_double
    t(40) = t(36) + t(39)
    t(41) = merge(1.0_c_double, 0.0_c_double, t(38) > t(40))
    t(42) = merge(1.0_c_double, 0.0_c_double, t(41) <= 0.5)
    t(43) = merge(1.0_c_double, 0.0_c_double, (t(35) > 0.5) .and. (t(42) > 0.5))
    t(44) = merge(1.0_c_double, 0.0_c_double, (t(31) > 0.5) .or. (t(43) > 0.5))
    t(45) = x(21)
    t(46) = 0.009692623792491282_c_double
    t(47) = merge(1.0_c_double, 0.0_c_double, t(45) > t(46))
    t(48) = 0.018827122887525093_c_double
    t(49) = merge(1.0_c_double, 0.0_c_double, t(45) > t(48))
    t(50) = merge(1.0_c_double, 0.0_c_double, t(49) <= 0.5)
    t(51) = merge(1.0_c_double, 0.0_c_double, (t(47) > 0.5) .and. (t(50) > 0.5))
    t(52) = merge(1.0_c_double, 0.0_c_double, t(51) <= 0.5)
    t(53) = merge(1.0_c_double, 0.0_c_double, (t(44) > 0.5) .and. (t(52) > 0.5))
    t(54) = merge(1.0_c_double, 0.0_c_double, (t(4) > 0.5) .and. (t(53) > 0.5))
    t(55) = t(18) + t(54)
    t(56) = t(4) * t(55)
    t(57) = x(3)
    t(58) = merge(1.0_c_double, 0.0_c_double, t(57) > 0.0)
    t(59) = abs(t(45))
    t(60) = 1.8535864018875968e-07_c_double
    t(61) = merge(1.0_c_double, 0.0_c_double, t(59) > t(60))
    t(62) = x(14)
    t(63) = abs(t(62))
    t(64) = 0.24505135983811854_c_double
    t(65) = merge(1.0_c_double, 0.0_c_double, t(63) > t(64))
    t(66) = merge(1.0_c_double, 0.0_c_double, t(61) > t(65))
    t(67) = merge(1.0_c_double, 0.0_c_double, t(66) > t(30))
    t(68) = x(16)
    t(69) = x(31)
    t(70) = t(68) - t(69)
    t(71) = t(68) + t(70)
    t(72) = -0.7436299111889012_c_double
    t(73) = merge(1.0_c_double, 0.0_c_double, t(71) > t(72))
    t(74) = x(29)
    t(75) = t(62) - t(74)
    t(76) = t(62) + t(75)
    t(77) = abs(t(76))
    t(78) = merge(1.0_c_double, 0.0_c_double, t(77) > t(63))
    t(79) = merge(1.0_c_double, 0.0_c_double, (t(73) > 0.5) .and. (t(78) > 0.5))
    t(80) = merge(1.0_c_double, 0.0_c_double, (t(67) > 0.5) .or. (t(79) > 0.5))
    t(81) = merge(1.0_c_double, 0.0_c_double, t(73) <= 0.5)
    t(82) = merge(1.0_c_double, 0.0_c_double, t(81) <= 0.5)
    t(83) = merge(1.0_c_double, 0.0_c_double, (t(80) > 0.5) .and. (t(82) > 0.5))
    t(84) = x(15)
    t(85) = 0.3267043376750957_c_double
    t(86) = merge(1.0_c_double, 0.0_c_double, t(84) > t(85))
    t(87) = merge(1.0_c_double, 0.0_c_double, (t(83) > 0.5) .or. (t(86) > 0.5))
    t(88) = merge(1.0_c_double, 0.0_c_double, (t(58) > 0.5) .and. (t(87) > 0.5))
    t(89) = t(18) + t(88)
    t(90) = t(58) * t(89)
    t(91) = x(4)
    t(92) = merge(1.0_c_double, 0.0_c_double, t(91) > 0.0)
    t(93) = merge(1.0_c_double, 0.0_c_double, (t(92) > 0.5) .and. (t(18) > 0.5))
    t(94) = t(18) + t(93)
    t(95) = t(92) * t(94)
    t(96) = x(22)
    t(97) = abs(t(96))
    t(98) = 3.7181363574760313e-07_c_double
    t(99) = merge(1.0_c_double, 0.0_c_double, t(97) > t(98))
    t(100) = merge(1.0_c_double, 0.0_c_double, t(2) <= 0.5)
    t(101) = merge(1.0_c_double, 0.0_c_double, (t(99) > 0.5) .and. (t(100) > 0.5))
    t(102) = x(5)
    t(103) = merge(1.0_c_double, 0.0_c_double, t(102) > 0.0)
    t(104) = merge(1.0_c_double, 0.0_c_double, (t(103) > 0.5) .and. (t(58) > 0.5))
    t(105) = x(27)
    t(106) = t(9) - t(105)
    t(107) = t(9) + t(106)
    t(108) = abs(t(107))
    t(109) = abs(t(9))
    t(110) = merge(1.0_c_double, 0.0_c_double, t(108) > t(109))
    t(111) = merge(1.0_c_double, 0.0_c_double, (t(104) > 0.5) .and. (t(110) > 0.5))
    t(112) = merge(1.0_c_double, 0.0_c_double, (t(101) > 0.5) .or. (t(111) > 0.5))
    t(113) = x(17)
    t(114) = 0.38153012288835064_c_double
    t(115) = merge(1.0_c_double, 0.0_c_double, t(113) > t(114))
    t(116) = merge(1.0_c_double, 0.0_c_double, (t(115) > 0.5) .and. (t(92) > 0.5))
    t(117) = merge(1.0_c_double, 0.0_c_double, (t(112) > 0.5) .or. (t(116) > 0.5))
    t(118) = x(34)
    t(119) = t(26) - t(118)
    t(120) = t(26) + t(119)
    t(121) = t(36) - t(120)
    t(122) = merge(1.0_c_double, 0.0_c_double, t(121) > t(40))
    t(123) = merge(1.0_c_double, 0.0_c_double, t(122) <= 0.5)
    t(124) = merge(1.0_c_double, 0.0_c_double, (t(117) > 0.5) .and. (t(123) > 0.5))
    t(125) = merge(1.0_c_double, 0.0_c_double, t(113) < 0.0)
    t(126) = merge(1.0_c_double, 0.0_c_double, t(37) > 0.0)
    t(127) = merge(1.0_c_double, 0.0_c_double, (t(125) > 0.5) .and. (t(126) > 0.5))
    t(128) = merge(1.0_c_double, 0.0_c_double, (t(124) > 0.5) .or. (t(127) > 0.5))
    t(129) = x(28)
    t(130) = t(22) - t(129)
    t(131) = 0.36313187287250914_c_double
    t(132) = merge(1.0_c_double, 0.0_c_double, t(130) > t(131))
    t(133) = merge(1.0_c_double, 0.0_c_double, (t(92) > 0.5) .and. (t(132) > 0.5))
    t(134) = merge(1.0_c_double, 0.0_c_double, (t(128) > 0.5) .or. (t(133) > 0.5))
    t(135) = merge(1.0_c_double, 0.0_c_double, t(4) <= 0.5)
    t(136) = merge(1.0_c_double, 0.0_c_double, (t(6) > 0.5) .and. (t(135) > 0.5))
    t(137) = 4.728795384050244e-07_c_double
    t(138) = merge(1.0_c_double, 0.0_c_double, t(26) > t(137))
    t(139) = 5.50810241779054e-07_c_double
    t(140) = merge(1.0_c_double, 0.0_c_double, t(26) > t(139))
    t(141) = merge(1.0_c_double, 0.0_c_double, t(140) <= 0.5)
    t(142) = merge(1.0_c_double, 0.0_c_double, (t(138) > 0.5) .and. (t(141) > 0.5))
    t(143) = merge(1.0_c_double, 0.0_c_double, (t(136) > 0.5) .and. (t(142) > 0.5))
    t(144) = merge(1.0_c_double, 0.0_c_double, (t(134) > 0.5) .or. (t(143) > 0.5))
    t(145) = 0.0013335622208004083_c_double
    t(146) = merge(1.0_c_double, 0.0_c_double, t(62) > t(145))
    t(147) = 0.0036112133624010886_c_double
    t(148) = merge(1.0_c_double, 0.0_c_double, t(62) > t(147))
    t(149) = merge(1.0_c_double, 0.0_c_double, t(148) <= 0.5)
    t(150) = merge(1.0_c_double, 0.0_c_double, (t(146) > 0.5) .and. (t(149) > 0.5))
    t(151) = merge(1.0_c_double, 0.0_c_double, (t(136) > 0.5) .and. (t(150) > 0.5))
    t(152) = merge(1.0_c_double, 0.0_c_double, (t(144) > 0.5) .or. (t(151) > 0.5))
    t(153) = 0.35781746965659833_c_double
    t(154) = merge(1.0_c_double, 0.0_c_double, t(9) > t(153))
    t(155) = merge(1.0_c_double, 0.0_c_double, (t(136) > 0.5) .and. (t(154) > 0.5))
    t(156) = merge(1.0_c_double, 0.0_c_double, t(155) <= 0.5)
    t(157) = merge(1.0_c_double, 0.0_c_double, (t(152) > 0.5) .and. (t(156) > 0.5))
    t(158) = x(9)
    t(159) = -0.001660906681723503_c_double
    t(160) = merge(1.0_c_double, 0.0_c_double, t(158) > t(159))
    t(161) = -0.0012568256937353652_c_double
    t(162) = merge(1.0_c_double, 0.0_c_double, t(158) > t(161))
    t(163) = merge(1.0_c_double, 0.0_c_double, t(162) <= 0.5)
    t(164) = merge(1.0_c_double, 0.0_c_double, (t(160) > 0.5) .and. (t(163) > 0.5))
    t(165) = merge(1.0_c_double, 0.0_c_double, (t(136) > 0.5) .and. (t(164) > 0.5))
    t(166) = merge(1.0_c_double, 0.0_c_double, (t(157) > 0.5) .or. (t(165) > 0.5))
    t(167) = 0.503982466050939_c_double
    t(168) = merge(1.0_c_double, 0.0_c_double, t(84) > t(167))
    t(169) = 0.504406962424266_c_double
    t(170) = merge(1.0_c_double, 0.0_c_double, t(84) > t(169))
    t(171) = merge(1.0_c_double, 0.0_c_double, t(170) <= 0.5)
    t(172) = merge(1.0_c_double, 0.0_c_double, (t(168) > 0.5) .and. (t(171) > 0.5))
    t(173) = merge(1.0_c_double, 0.0_c_double, (t(166) > 0.5) .or. (t(172) > 0.5))
    t(174) = abs(t(37))
    t(175) = 3.9252532078113505e-07_c_double
    t(176) = merge(1.0_c_double, 0.0_c_double, t(174) > t(175))
    t(177) = merge(1.0_c_double, 0.0_c_double, t(92) <= 0.5)
    t(178) = merge(1.0_c_double, 0.0_c_double, (t(176) > 0.5) .and. (t(177) > 0.5))
    t(179) = x(24)
    t(180) = t(158) - t(179)
    t(181) = t(158) + t(180)
    t(182) = t(36) - t(181)
    t(183) = merge(1.0_c_double, 0.0_c_double, t(182) > t(40))
    t(184) = merge(1.0_c_double, 0.0_c_double, (t(183) > 0.5) .and. (t(4) > 0.5))
    t(185) = merge(1.0_c_double, 0.0_c_double, t(75) < 0.0)
    t(186) = merge(1.0_c_double, 0.0_c_double, t(185) <= 0.5)
    t(187) = merge(1.0_c_double, 0.0_c_double, (t(184) > 0.5) .and. (t(186) > 0.5))
    t(188) = x(30)
    t(189) = t(84) - t(188)
    t(190) = t(84) + t(189)
    t(191) = abs(t(190))
    t(192) = abs(t(84))
    t(193) = merge(1.0_c_double, 0.0_c_double, t(191) > t(192))
    t(194) = merge(1.0_c_double, 0.0_c_double, (t(187) > 0.5) .and. (t(193) > 0.5))
    t(195) = merge(1.0_c_double, 0.0_c_double, (t(178) > 0.5) .or. (t(194) > 0.5))
    t(196) = x(32)
    t(197) = t(113) - t(196)
    t(198) = t(113) + t(197)
    t(199) = abs(t(198))
    t(200) = 2.139883523845514e-07_c_double
    t(201) = merge(1.0_c_double, 0.0_c_double, t(199) > t(200))
    t(202) = merge(1.0_c_double, 0.0_c_double, t(201) <= 0.5)
    t(203) = merge(1.0_c_double, 0.0_c_double, t(198) < 0.0)
    t(204) = merge(1.0_c_double, 0.0_c_double, (t(202) > 0.5) .and. (t(203) > 0.5))
    t(205) = merge(1.0_c_double, 0.0_c_double, (t(195) > 0.5) .or. (t(204) > 0.5))
    t(206) = x(38)
    t(207) = t(37) - t(206)
    t(208) = t(37) + t(207)
    t(209) = t(37) * t(208)
    t(210) = merge(1.0_c_double, 0.0_c_double, t(209) < 0.0)
    t(211) = abs(t(208))
    t(212) = merge(1.0_c_double, 0.0_c_double, t(211) > t(39))
    t(213) = merge(1.0_c_double, 0.0_c_double, (t(210) > 0.5) .and. (t(212) > 0.5))
    t(214) = t(9) * t(107)
    t(215) = merge(1.0_c_double, 0.0_c_double, t(214) < 0.0)
    t(216) = merge(1.0_c_double, 0.0_c_double, t(108) > t(36))
    t(217) = merge(1.0_c_double, 0.0_c_double, (t(215) > 0.5) .and. (t(216) > 0.5))
    t(218) = merge(1.0_c_double, 0.0_c_double, t(217) <= 0.5)
    t(219) = merge(1.0_c_double, 0.0_c_double, (t(213) > 0.5) .and. (t(218) > 0.5))
    t(220) = merge(1.0_c_double, 0.0_c_double, (t(205) > 0.5) .or. (t(219) > 0.5))
    if (all(t(21) /= [0.0_c_double, 1.0_c_double, 2.0_c_double])) return
    s(1) = int(t(21), c_int)
    if (all(t(56) /= [0.0_c_double, 1.0_c_double, 2.0_c_double])) return
    s(2) = int(t(56), c_int)
    if (all(t(90) /= [0.0_c_double, 1.0_c_double, 2.0_c_double])) return
    s(3) = int(t(90), c_int)
    if (all(t(95) /= [0.0_c_double, 1.0_c_double, 2.0_c_double])) return
    s(4) = int(t(95), c_int)
    if (all(t(173) /= [0.0_c_double, 1.0_c_double, 2.0_c_double])) return
    s(5) = int(t(173), c_int)
    if (all(t(220) /= [0.0_c_double, 1.0_c_double, 2.0_c_double])) return
    s(6) = int(t(220), c_int)
    step = 0
  end function step

  integer(c_int) function resistance(s,table,r) bind(C,name="resistance")
    integer(c_int), intent(in) :: s(6)
    real(c_double), intent(in) :: table(3,6)
    real(c_double), intent(out) :: r(6)
    integer :: j
    resistance = 1
    do j = 1, 6
      if (s(j) < 0 .or. s(j) > 2) return
      r(j) = table(s(j)+1,j)
      if (.not. ieee_is_finite(r(j)) .or. r(j) < 0) return
    end do
    resistance = 0
  end function resistance
end module portswitch_model
