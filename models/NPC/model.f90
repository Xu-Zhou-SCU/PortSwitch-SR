module portswitch_model
  use iso_c_binding
  use ieee_arithmetic, only: ieee_is_finite
  implicit none
contains
  integer(c_int) function step(x,s) bind(C,name="step")
    real(c_double), intent(in) :: x(45)
    integer(c_int), intent(out) :: s(6)
    real(c_double) :: t(156)
    step = 1
    if (.not. all(ieee_is_finite(x))) return
    t(1) = x(1)
    t(2) = merge(1.0_c_double, 0.0_c_double, t(1) > 0.0)
    t(3) = 1.0_c_double
    t(4) = merge(1.0_c_double, 0.0_c_double, (t(2) > 0.5) .and. (t(3) > 0.5))
    t(5) = t(3) + t(4)
    t(6) = t(2) * t(5)
    t(7) = x(2)
    t(8) = merge(1.0_c_double, 0.0_c_double, t(7) > 0.0)
    t(9) = x(13)
    t(10) = 0.23049683697852186_c_double
    t(11) = merge(1.0_c_double, 0.0_c_double, t(9) > t(10))
    t(12) = merge(1.0_c_double, 0.0_c_double, t(11) <= 0.5)
    t(13) = x(19)
    t(14) = -9.817446187643242e-08_c_double
    t(15) = merge(1.0_c_double, 0.0_c_double, t(13) > t(14))
    t(16) = t(12) * t(15)
    t(17) = 0.5_c_double
    t(18) = merge(1.0_c_double, 0.0_c_double, t(16) > t(17))
    t(19) = x(20)
    t(20) = 0.010453912042398147_c_double
    t(21) = merge(1.0_c_double, 0.0_c_double, t(19) > t(20))
    t(22) = merge(1.0_c_double, 0.0_c_double, t(21) <= 0.5)
    t(23) = 0.0_c_double
    t(24) = x(23)
    t(25) = t(23) - t(24)
    t(26) = 1e-06_c_double
    t(27) = t(23) + t(26)
    t(28) = merge(1.0_c_double, 0.0_c_double, t(25) > t(27))
    t(29) = merge(1.0_c_double, 0.0_c_double, t(28) <= 0.5)
    t(30) = merge(1.0_c_double, 0.0_c_double, (t(22) > 0.5) .and. (t(29) > 0.5))
    t(31) = merge(1.0_c_double, 0.0_c_double, (t(18) > 0.5) .or. (t(30) > 0.5))
    t(32) = merge(1.0_c_double, 0.0_c_double, (t(8) > 0.5) .and. (t(31) > 0.5))
    t(33) = t(3) + t(32)
    t(34) = t(8) * t(33)
    t(35) = x(3)
    t(36) = merge(1.0_c_double, 0.0_c_double, t(35) > 0.0)
    t(37) = x(21)
    t(38) = abs(t(37))
    t(39) = 1.8535864018875968e-07_c_double
    t(40) = merge(1.0_c_double, 0.0_c_double, t(38) > t(39))
    t(41) = x(14)
    t(42) = abs(t(41))
    t(43) = 0.24505135983811854_c_double
    t(44) = merge(1.0_c_double, 0.0_c_double, t(42) > t(43))
    t(45) = merge(1.0_c_double, 0.0_c_double, t(40) > t(44))
    t(46) = merge(1.0_c_double, 0.0_c_double, t(45) > t(17))
    t(47) = x(16)
    t(48) = x(31)
    t(49) = t(47) - t(48)
    t(50) = t(47) + t(49)
    t(51) = -0.7436299111889012_c_double
    t(52) = merge(1.0_c_double, 0.0_c_double, t(50) > t(51))
    t(53) = x(29)
    t(54) = t(41) - t(53)
    t(55) = t(41) + t(54)
    t(56) = abs(t(55))
    t(57) = merge(1.0_c_double, 0.0_c_double, t(56) > t(42))
    t(58) = merge(1.0_c_double, 0.0_c_double, (t(52) > 0.5) .and. (t(57) > 0.5))
    t(59) = merge(1.0_c_double, 0.0_c_double, (t(46) > 0.5) .or. (t(58) > 0.5))
    t(60) = merge(1.0_c_double, 0.0_c_double, (t(36) > 0.5) .and. (t(59) > 0.5))
    t(61) = t(3) + t(60)
    t(62) = t(36) * t(61)
    t(63) = x(4)
    t(64) = merge(1.0_c_double, 0.0_c_double, t(63) > 0.0)
    t(65) = merge(1.0_c_double, 0.0_c_double, (t(64) > 0.5) .and. (t(3) > 0.5))
    t(66) = t(3) + t(65)
    t(67) = t(64) * t(66)
    t(68) = x(22)
    t(69) = abs(t(68))
    t(70) = 3.7181363574760313e-07_c_double
    t(71) = merge(1.0_c_double, 0.0_c_double, t(69) > t(70))
    t(72) = merge(1.0_c_double, 0.0_c_double, t(2) <= 0.5)
    t(73) = merge(1.0_c_double, 0.0_c_double, (t(71) > 0.5) .and. (t(72) > 0.5))
    t(74) = x(5)
    t(75) = merge(1.0_c_double, 0.0_c_double, t(74) > 0.0)
    t(76) = merge(1.0_c_double, 0.0_c_double, (t(75) > 0.5) .and. (t(36) > 0.5))
    t(77) = x(12)
    t(78) = x(27)
    t(79) = t(77) - t(78)
    t(80) = t(77) + t(79)
    t(81) = abs(t(80))
    t(82) = abs(t(77))
    t(83) = merge(1.0_c_double, 0.0_c_double, t(81) > t(82))
    t(84) = merge(1.0_c_double, 0.0_c_double, (t(76) > 0.5) .and. (t(83) > 0.5))
    t(85) = merge(1.0_c_double, 0.0_c_double, (t(73) > 0.5) .or. (t(84) > 0.5))
    t(86) = x(17)
    t(87) = 0.38153012288835064_c_double
    t(88) = merge(1.0_c_double, 0.0_c_double, t(86) > t(87))
    t(89) = merge(1.0_c_double, 0.0_c_double, (t(88) > 0.5) .and. (t(64) > 0.5))
    t(90) = merge(1.0_c_double, 0.0_c_double, (t(85) > 0.5) .or. (t(89) > 0.5))
    t(91) = x(34)
    t(92) = t(13) - t(91)
    t(93) = t(13) + t(92)
    t(94) = t(23) - t(93)
    t(95) = merge(1.0_c_double, 0.0_c_double, t(94) > t(27))
    t(96) = merge(1.0_c_double, 0.0_c_double, t(95) <= 0.5)
    t(97) = merge(1.0_c_double, 0.0_c_double, (t(90) > 0.5) .and. (t(96) > 0.5))
    t(98) = merge(1.0_c_double, 0.0_c_double, t(86) < 0.0)
    t(99) = merge(1.0_c_double, 0.0_c_double, t(24) > 0.0)
    t(100) = merge(1.0_c_double, 0.0_c_double, (t(98) > 0.5) .and. (t(99) > 0.5))
    t(101) = merge(1.0_c_double, 0.0_c_double, (t(97) > 0.5) .or. (t(100) > 0.5))
    t(102) = x(28)
    t(103) = t(9) - t(102)
    t(104) = 0.36313187287250914_c_double
    t(105) = merge(1.0_c_double, 0.0_c_double, t(103) > t(104))
    t(106) = merge(1.0_c_double, 0.0_c_double, (t(64) > 0.5) .and. (t(105) > 0.5))
    t(107) = merge(1.0_c_double, 0.0_c_double, (t(101) > 0.5) .or. (t(106) > 0.5))
    t(108) = abs(t(24))
    t(109) = 3.9252532078113505e-07_c_double
    t(110) = merge(1.0_c_double, 0.0_c_double, t(108) > t(109))
    t(111) = merge(1.0_c_double, 0.0_c_double, t(64) <= 0.5)
    t(112) = merge(1.0_c_double, 0.0_c_double, (t(110) > 0.5) .and. (t(111) > 0.5))
    t(113) = x(9)
    t(114) = x(24)
    t(115) = t(113) - t(114)
    t(116) = t(113) + t(115)
    t(117) = t(23) - t(116)
    t(118) = merge(1.0_c_double, 0.0_c_double, t(117) > t(27))
    t(119) = merge(1.0_c_double, 0.0_c_double, (t(118) > 0.5) .and. (t(8) > 0.5))
    t(120) = merge(1.0_c_double, 0.0_c_double, t(54) < 0.0)
    t(121) = merge(1.0_c_double, 0.0_c_double, t(120) <= 0.5)
    t(122) = merge(1.0_c_double, 0.0_c_double, (t(119) > 0.5) .and. (t(121) > 0.5))
    t(123) = x(15)
    t(124) = x(30)
    t(125) = t(123) - t(124)
    t(126) = t(123) + t(125)
    t(127) = abs(t(126))
    t(128) = abs(t(123))
    t(129) = merge(1.0_c_double, 0.0_c_double, t(127) > t(128))
    t(130) = merge(1.0_c_double, 0.0_c_double, (t(122) > 0.5) .and. (t(129) > 0.5))
    t(131) = merge(1.0_c_double, 0.0_c_double, (t(112) > 0.5) .or. (t(130) > 0.5))
    t(132) = x(32)
    t(133) = t(86) - t(132)
    t(134) = t(86) + t(133)
    t(135) = abs(t(134))
    t(136) = 2.139883523845514e-07_c_double
    t(137) = merge(1.0_c_double, 0.0_c_double, t(135) > t(136))
    t(138) = merge(1.0_c_double, 0.0_c_double, t(137) <= 0.5)
    t(139) = merge(1.0_c_double, 0.0_c_double, t(134) < 0.0)
    t(140) = merge(1.0_c_double, 0.0_c_double, (t(138) > 0.5) .and. (t(139) > 0.5))
    t(141) = merge(1.0_c_double, 0.0_c_double, (t(131) > 0.5) .or. (t(140) > 0.5))
    t(142) = x(38)
    t(143) = t(24) - t(142)
    t(144) = t(24) + t(143)
    t(145) = t(24) * t(144)
    t(146) = merge(1.0_c_double, 0.0_c_double, t(145) < 0.0)
    t(147) = abs(t(144))
    t(148) = merge(1.0_c_double, 0.0_c_double, t(147) > t(26))
    t(149) = merge(1.0_c_double, 0.0_c_double, (t(146) > 0.5) .and. (t(148) > 0.5))
    t(150) = t(77) * t(80)
    t(151) = merge(1.0_c_double, 0.0_c_double, t(150) < 0.0)
    t(152) = merge(1.0_c_double, 0.0_c_double, t(81) > t(23))
    t(153) = merge(1.0_c_double, 0.0_c_double, (t(151) > 0.5) .and. (t(152) > 0.5))
    t(154) = merge(1.0_c_double, 0.0_c_double, t(153) <= 0.5)
    t(155) = merge(1.0_c_double, 0.0_c_double, (t(149) > 0.5) .and. (t(154) > 0.5))
    t(156) = merge(1.0_c_double, 0.0_c_double, (t(141) > 0.5) .or. (t(155) > 0.5))
    if (all(t(6) /= [0.0_c_double, 1.0_c_double, 2.0_c_double])) return
    s(1) = int(t(6), c_int)
    if (all(t(34) /= [0.0_c_double, 1.0_c_double, 2.0_c_double])) return
    s(2) = int(t(34), c_int)
    if (all(t(62) /= [0.0_c_double, 1.0_c_double, 2.0_c_double])) return
    s(3) = int(t(62), c_int)
    if (all(t(67) /= [0.0_c_double, 1.0_c_double, 2.0_c_double])) return
    s(4) = int(t(67), c_int)
    if (all(t(107) /= [0.0_c_double, 1.0_c_double, 2.0_c_double])) return
    s(5) = int(t(107), c_int)
    if (all(t(156) /= [0.0_c_double, 1.0_c_double, 2.0_c_double])) return
    s(6) = int(t(156), c_int)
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
