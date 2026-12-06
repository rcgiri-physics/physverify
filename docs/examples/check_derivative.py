"""Check an analytic gradient against finite differences, catching a sign error."""

from physverify.identities import check_derivative


def lj_energy(r: float) -> float:
    return 4.0 * (r**-12 - r**-6)


def lj_force_gradient(r: float) -> float:
    return 4.0 * (-12.0 * r**-13 + 6.0 * r**-7)


def lj_gradient_wrong_sign(r: float) -> float:
    return 4.0 * (-12.0 * r**-13 - 6.0 * r**-7)


points = [1.05, 1.3, 1.8]
good = check_derivative(lj_energy, lj_force_gradient, points)
bad = check_derivative(lj_energy, lj_gradient_wrong_sign, points)
print(good.status, "analytic gradient:", good.message.split("; ")[0])
print(bad.status, "wrong sign:", bad.message.split("; ")[0])
