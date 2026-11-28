"""
FUNCIÓN GENERADORA DE MOMENTOS (FGM) - Solucionador por consola

Idea central:    M(t) = E[ e^(tX) ]
Propiedad clave: la n-ésima derivada de M(t) evaluada en t = 0 da el momento E[X^n]
    E[X]     = M'(0)
    E[X^2]   = M''(0)
    Var(X)   = E[X^2] - (E[X])^2
Con el 3er y 4to momento se obtienen la asimetría y la curtosis.

Requiere:  pip install sympy matplotlib
Ejecutar:  python fgm_paso_a_paso.py
"""

import numpy as np
import matplotlib.pyplot as plt
import sympy as sp

t = sp.symbols("t")  # la variable de la FGM


# ----------------------------------------------------------------------
# Utilidades de entrada y formato
# ----------------------------------------------------------------------
def leer_con_texto(mensaje):
    """Pide un número (acepta 0.2, 0,2 o fracciones como 2/758). Devuelve (valor, texto escrito)."""
    while True:
        texto = input(mensaje).strip().replace(",", ".")
        try:
            return sp.Rational(texto), texto
        except (ValueError, TypeError):
            print("  Valor no válido, intenta de nuevo.")


def leer_numero(mensaje):
    """Igual que leer_con_texto, pero devuelve solo el valor."""
    return leer_con_texto(mensaje)[0]


def leer_entero_positivo(mensaje):
    """Pide un entero mayor que cero."""
    while True:
        valor = leer_numero(mensaje)
        if valor > 0 and valor == int(valor):
            return int(valor)
        print("  Debe ser un entero positivo.")


def num(valor):
    """Número limpio: entero si lo es, o decimal con 4 cifras."""
    valor = sp.simplify(valor)
    return str(valor) if valor.is_integer else f"{float(valor):.4f}"


# ----------------------------------------------------------------------
# NÚCLEO: dada M(t), calcula los momentos y las medidas que se derivan
# ----------------------------------------------------------------------
def resolver_desde_M(M, texto_M=None):
    """Calcula media, varianza, asimetría y curtosis. Devuelve (media, varianza)."""
    print("\nM(t) =", texto_M or sp.simplify(M))

    # Verificación: toda FGM cumple M(0) = 1
    try:
        valida = abs(float(M.subs(t, 0)) - 1) < 1e-9
    except TypeError:  # M(0) no está definida
        valida = False
    if not valida:
        print("M(0) debe ser 1: la función no es una FGM válida. Revísala.")
        return None
    print("Verificación: M(0) = 1  OK")

    # Derivar k veces y evaluar en t = 0 da el momento E[X^k]
    m1, m2, m3, m4 = [sp.simplify(sp.diff(M, t, k).subs(t, 0)) for k in (1, 2, 3, 4)]
    varianza = sp.simplify(m2 - m1**2)                       # Var = E[X^2] - (E[X])^2
    sigma = sp.sqrt(varianza)

    print(f"E[X]   = M'(0)    = {num(m1)}")
    print(f"E[X^2] = M''(0)   = {num(m2)}")
    print(f"E[X^3] = M'''(0)  = {num(m3)}")
    print(f"E[X^4] = M''''(0) = {num(m4)}")
    print(f"Var(X) = E[X^2] - (E[X])^2 = {num(varianza)}   (desviación estándar = {num(sigma)})")

    if varianza != 0:
        # Momentos centrales a partir de los momentos respecto al origen
        mu3 = m3 - 3 * m1 * m2 + 2 * m1**3
        mu4 = m4 - 4 * m1 * m3 + 6 * m1**2 * m2 - 3 * m1**4
        asimetria = sp.simplify(mu3 / sigma**3)
        curtosis = sp.simplify(mu4 / varianza**2)
        print(f"Asimetría = {num(asimetria)}  ({interpretar_asimetria(float(asimetria))})")
        print(f"Curtosis  = {num(curtosis)}  ({interpretar_curtosis(float(curtosis) - 3)})")

    graficar_M(M, float(m1), float(sigma))
    return m1, varianza


def interpretar_asimetria(a):
    """Texto corto según el signo de la asimetría."""
    if a < -0.5:
        return "cola larga a la izquierda"
    if a > 0.5:
        return "cola larga a la derecha"
    return "aproximadamente simétrica"


def interpretar_curtosis(exceso):
    """Texto corto comparando con la normal (curtosis 3, exceso 0)."""
    if exceso > 0.5:
        return "colas más pesadas que la normal"
    if exceso < -0.5:
        return "colas más ligeras que la normal"
    return "colas similares a la normal"


# ----------------------------------------------------------------------
# Gráficas (se guardan como PNG y se muestran al terminar la opción)
# ----------------------------------------------------------------------
def graficar_M(M, media, sigma):
    """Curva de M(t) con su tangente en t = 0: la pendiente de la tangente es E[X]."""
    h = 2 / (1 + abs(media) + sigma)               # ventana pequeña alrededor de t = 0
    tt = np.linspace(-h, h, 400)
    f = sp.lambdify(t, M, "numpy")
    yy = np.array(f(tt), dtype=float)
    yy[~np.isfinite(yy)] = np.nan
    plt.figure("M(t)", figsize=(7, 4.5))
    plt.plot(tt, yy, color="#14213D", lw=2.5, label="M(t)")
    plt.plot(tt, 1 + media * tt, "--", color="#0B6665", lw=2,
             label=f"Tangente en t = 0 (pendiente = E[X] = {media:.2f})")
    plt.scatter([0], [1], color="#B85410", zorder=3, label="M(0) = 1")
    plt.ylim(0, np.nanmax(yy) * 1.1)
    plt.xlabel("t")
    plt.ylabel("M(t)")
    plt.title("Función generadora de momentos")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("grafica_M_t.png", dpi=150)


def graficar_distribucion(xs, ps, media, sigma):
    """Barras de p(x) con la media y la banda de ±1 desviación estándar."""
    ancho = 0.9 * min(np.diff(sorted(xs))) if len(xs) > 1 else 0.5
    plt.figure("Distribución", figsize=(7, 4.5))
    plt.bar(xs, ps, width=ancho, color="#7B2D8E", edgecolor="white")
    plt.axvspan(media - sigma, media + sigma, color="#B85410", alpha=0.15, label="±1 desviación estándar")
    plt.axvline(media, color="#B85410", ls="--", lw=2, label=f"Media = {media:.2f}")
    plt.xlabel("x")
    plt.ylabel("p(x)")
    plt.title("Distribución de X")
    plt.legend()
    plt.tight_layout()
    plt.savefig("grafica_distribucion.png", dpi=150)


# ----------------------------------------------------------------------
# Distribuciones conocidas: cada una devuelve (nombre, M(t), parámetros)
# ----------------------------------------------------------------------
def crear_poisson():
    lam = leer_numero("  λ: ")
    return f"Poisson({lam})", sp.exp(lam * (sp.exp(t) - 1)), {"tipo": "poisson", "lam": lam}


def crear_binomial():
    n = leer_entero_positivo("  n: ")
    p = leer_numero("  p (entre 0 y 1): ")
    return f"Binomial({n}, {p})", (1 - p + p * sp.exp(t)) ** n, {"tipo": "binomial", "n": n, "p": p}


def crear_exponencial():
    lam = leer_numero("  λ (mayor que 0): ")
    return f"Exponencial({lam})", lam / (lam - t), {"tipo": "exponencial"}


def crear_normal():
    mu = leer_numero("  μ: ")
    var = leer_numero("  σ²: ")
    return f"Normal({mu}, {var})", sp.exp(mu * t + var * t**2 / 2), {"tipo": "normal", "mu": mu, "var": var}


DISTRIBUCIONES = {
    "1": ("Poisson", crear_poisson),
    "2": ("Binomial", crear_binomial),
    "3": ("Exponencial", crear_exponencial),
    "4": ("Normal", crear_normal),
}


def elegir_distribucion():
    """Muestra el catálogo y devuelve (nombre, M, parámetros) o None."""
    for clave, (nombre, _) in DISTRIBUCIONES.items():
        print(f"   {clave}. {nombre}")
    opcion = input("  Distribución: ").strip()
    if opcion not in DISTRIBUCIONES:
        print("  Opción no válida.")
        return None
    return DISTRIBUCIONES[opcion][1]()


# ----------------------------------------------------------------------
# Opciones del menú
# ----------------------------------------------------------------------
def opcion_tabla():
    """Variable discreta: valores x con sus probabilidades p(x). M(t) = Σ p(x)·e^(t·x)."""
    n = leer_entero_positivo("¿Cuántos valores distintos toma X? ")
    M, suma_p, terminos, xs, ps = 0, 0, [], [], []
    for i in range(1, n + 1):
        x, texto_x = leer_con_texto(f"  x{i}: ")
        p, texto_p = leer_con_texto(f"  p(x{i}) (ej: 2/758): ")
        M += p * sp.exp(t * x)               # término p(x)·e^(t·x)
        suma_p += p
        xs.append(float(x))
        ps.append(float(p))
        terminos.append(f"({texto_p})e^({texto_x}t)")
    if suma_p != 1:
        print(f"\nAviso: las probabilidades suman {float(suma_p):.4f}, deberían sumar 1.")
        if input("¿Continuar de todos modos? (s/n): ").lower() != "s":
            return
    resultado = resolver_desde_M(M, " + ".join(terminos))
    if resultado:
        graficar_distribucion(xs, ps, float(resultado[0]), float(sp.sqrt(resultado[1])))


def opcion_distribucion():
    """Distribución conocida: se arma M(t) con la fórmula del catálogo."""
    datos = elegir_distribucion()
    if datos:
        nombre, M, _ = datos
        print("\nX ~", nombre)
        resolver_desde_M(M)


def opcion_M_directa():
    """El ejercicio ya da M(t): se escribe y se resuelve."""
    print("Usa exp(t) en vez de e^t. Ejemplo: (0.3+0.7*exp(t))^5")
    texto = input("M(t) = ").strip().replace("^", "**")
    try:
        M = sp.sympify(texto, locals={"t": t})
    except (sp.SympifyError, SyntaxError, TypeError):
        print("No pude interpretar la expresión.")
        return
    if M.free_symbols - {t}:
        print("Solo se permite la variable t y números.")
        return
    resolver_desde_M(sp.nsimplify(M, rational=True))  # 0.3 -> 3/10, cálculo exacto


def reconocer_suma(p1, p2):
    """Por UNICIDAD: si M_X·M_Y tiene la forma de una familia conocida, X+Y pertenece a ella."""
    if p1["tipo"] == p2["tipo"] == "poisson":
        return f"Poisson({p1['lam'] + p2['lam']})"
    if p1["tipo"] == p2["tipo"] == "normal":
        return f"Normal({p1['mu'] + p2['mu']}, {p1['var'] + p2['var']})"
    if p1["tipo"] == p2["tipo"] == "binomial" and p1["p"] == p2["p"]:
        return f"Binomial({p1['n'] + p2['n']}, {p1['p']})"
    return None


def opcion_suma():
    """Suma de independientes: M_(X+Y)(t) = M_X(t)·M_Y(t)."""
    print("Variable X:")
    d1 = elegir_distribucion()
    if not d1:
        return
    print("Variable Y:")
    d2 = elegir_distribucion()
    if not d2:
        return
    n1, M1, p1 = d1
    n2, M2, p2 = d2
    print(f"\nX ~ {n1},  Y ~ {n2}   →   M_(X+Y)(t) = M_X(t) · M_Y(t)")
    familia = reconocer_suma(p1, p2)
    if familia:
        print(f"Por unicidad: X + Y ~ {familia}")
    resolver_desde_M(sp.simplify(M1 * M2))


# ----------------------------------------------------------------------
# Programa principal
# ----------------------------------------------------------------------
def main():
    acciones = {"1": opcion_tabla, "2": opcion_distribucion,
                "3": opcion_M_directa, "4": opcion_suma}
    while True:
        print("\n--- FUNCIÓN GENERADORA DE MOMENTOS ---")
        print("1. Tabla de valores y probabilidades")
        print("2. Distribución conocida")
        print("3. Me dan M(t)")
        print("4. Suma de independientes")
        print("0. Salir")
        opcion = input("Opción: ").strip()
        if opcion == "0":
            break
        if opcion in acciones:
            acciones[opcion]()
            plt.show()   # muestra las gráficas (cierra la ventana para continuar)
        else:
            print("Opción no válida.")


if __name__ == "__main__":
    main()
