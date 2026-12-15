module portswitch_model
  use iso_c_binding
  use ieee_arithmetic, only: ieee_is_finite
  implicit none
contains
  integer(c_int) function step(x,s) bind(C,name="step")
    real(c_double), intent(in) :: x(49)
    integer(c_int), intent(out) :: s(6)
    real(c_double) :: t(60)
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
    t(10) = -0.00016496540833436712_c_double
    t(11) = merge(1.0_c_double, 0.0_c_double, t(9) > t(10))
    t(12) = merge(1.0_c_double, 0.0_c_double, (t(8) > 0.5) .and. (t(11) > 0.5))
    t(13) = t(3) + t(12)
    t(14) = t(8) * t(13)
    t(15) = x(3)
    t(16) = merge(1.0_c_double, 0.0_c_double, t(15) > 0.0)
    t(17) = x(23)
    t(18) = x(38)
    t(19) = t(17) - t(18)
    t(20) = -0.0002478520297554182_c_double
    t(21) = merge(1.0_c_double, 0.0_c_double, t(19) > t(20))
    t(22) = merge(1.0_c_double, 0.0_c_double, (t(16) > 0.5) .and. (t(21) > 0.5))
    t(23) = t(3) + t(22)
    t(24) = t(16) * t(23)
    t(25) = x(4)
    t(26) = merge(1.0_c_double, 0.0_c_double, t(25) > 0.0)
    t(27) = merge(1.0_c_double, 0.0_c_double, (t(26) > 0.5) .and. (t(3) > 0.5))
    t(28) = t(3) + t(27)
    t(29) = t(26) * t(28)
    t(30) = x(5)
    t(31) = merge(1.0_c_double, 0.0_c_double, t(30) > 0.0)
    t(32) = x(17)
    t(33) = abs(t(32))
    t(34) = 0.009458661068698443_c_double
    t(35) = merge(1.0_c_double, 0.0_c_double, t(33) > t(34))
    t(36) = x(26)
    t(37) = abs(t(36))
    t(38) = 4.436971582872792e-07_c_double
    t(39) = merge(1.0_c_double, 0.0_c_double, t(37) > t(38))
    t(40) = merge(1.0_c_double, 0.0_c_double, (t(35) > 0.5) .and. (t(39) > 0.5))
    t(41) = merge(1.0_c_double, 0.0_c_double, t(40) <= 0.5)
    t(42) = 0.5_c_double
    t(43) = merge(1.0_c_double, 0.0_c_double, t(41) > t(42))
    t(44) = merge(1.0_c_double, 0.0_c_double, (t(31) > 0.5) .and. (t(43) > 0.5))
    t(45) = t(3) + t(44)
    t(46) = t(31) * t(45)
    t(47) = x(6)
    t(48) = merge(1.0_c_double, 0.0_c_double, t(47) > 0.0)
    t(49) = x(27)
    t(50) = abs(t(49))
    t(51) = 4.154820881052592e-07_c_double
    t(52) = merge(1.0_c_double, 0.0_c_double, t(50) > t(51))
    t(53) = -0.00043384503919028603_c_double
    t(54) = merge(1.0_c_double, 0.0_c_double, t(9) > t(53))
    t(55) = merge(1.0_c_double, 0.0_c_double, t(52) > t(54))
    t(56) = merge(1.0_c_double, 0.0_c_double, t(55) <= 0.5)
    t(57) = merge(1.0_c_double, 0.0_c_double, t(56) > t(42))
    t(58) = merge(1.0_c_double, 0.0_c_double, (t(48) > 0.5) .and. (t(57) > 0.5))
    t(59) = t(3) + t(58)
    t(60) = t(48) * t(59)
    if (all(t(6) /= [0.0_c_double, 1.0_c_double, 2.0_c_double])) return
    s(1) = int(t(6), c_int)
    if (all(t(14) /= [0.0_c_double, 1.0_c_double, 2.0_c_double])) return
    s(2) = int(t(14), c_int)
    if (all(t(24) /= [0.0_c_double, 1.0_c_double, 2.0_c_double])) return
    s(3) = int(t(24), c_int)
    if (all(t(29) /= [0.0_c_double, 1.0_c_double, 2.0_c_double])) return
    s(4) = int(t(29), c_int)
    if (all(t(46) /= [0.0_c_double, 1.0_c_double, 2.0_c_double])) return
    s(5) = int(t(46), c_int)
    if (all(t(60) /= [0.0_c_double, 1.0_c_double, 2.0_c_double])) return
    s(6) = int(t(60), c_int)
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
