from jaxtyping import Array, Complex, Float

Coeff = Complex[Array, "s k n Gx Gy Gz"]
Occ = Float[Array, "s k n"]
KPoint = Float[Array, "nk 3"]
