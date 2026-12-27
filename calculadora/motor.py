"""IntegraLab: cálculo simbólico local y explicación pedagógica.
No evalúa código del alumno. Construye expresiones SymPy mediante gramática cerrada.
"""
import json
import re
import math
import warnings
from dataclasses import dataclass
import sympy as sp
from sympy.integrals.manualintegrate import integral_steps
from sympy.calculus.util import continuous_domain

VERSION = "1.0"
MAX_INPUT = 800

class MathProblem(Exception):
    pass

def require(ok, msg="La notación no está admitida. Usa los botones del teclado matemático."):
    if not ok:
        raise MathProblem(msg)

def L(e):
    return sp.latex(e, mul_symbol="dot", fold_short_frac=False, symbol_names={d:d.name for d in e.atoms(sp.Dummy)} if isinstance(e,sp.Basic) else {})

def text(e):
    return str(e).replace("**", "^")

def step(title, explanation, formula=""):
    return {"titulo": title, "explicacion": explanation, "latex": formula}

def result(problem, method, steps, answer, description, check, state="exacto"):
    return {"interpretacion": description, "problema_latex": problem, "metodo": method,
            "pasos": steps if len(steps)<=210 else steps[:195]+[step("Desarrollo abreviado","Se omiten algunos pasos intermedios por la extensión del problema.")]+steps[-14:], "resultado_latex": answer, "resultado_texto": description,
            "comprobacion": check, "estado": state}

def group(s, i, left="{", right="}"):
    while i < len(s) and s[i].isspace():
        i += 1
    require(i < len(s) and s[i] == left, f"Falta un grupo {left}…{right}.")
    d = 1
    for j in range(i + 1, len(s)):
        if s[j] == left:
            d += 1
        elif s[j] == right:
            d -= 1
            if not d:
                return s[i + 1:j], j + 1
    raise MathProblem("Hay un grupo sin cerrar.")

def script_arg(s, i):
    while i < len(s) and s[i].isspace():
        i += 1
    require(i < len(s), "Falta un límite o exponente.")
    if s[i] == "{":
        return group(s, i)
    if s[i] == "\\":
        m = re.match(r"\\[A-Za-z]+", s[i:])
        require(m)
        return m[0], i + len(m[0])
    m = re.match(r"[+-]?(?:\d+(?:\.\d+)?|[a-z])", s[i:])
    require(m, "Los límites con varios símbolos deben escribirse entre llaves.")
    return m[0], i + len(m[0])

def split_top(s, delimiters=","):
    """Divide sólo fuera de paréntesis, llaves y corchetes."""
    depth = 0
    last = 0
    parts = []
    for i, c in enumerate(s):
        if c in "([{":
            depth += 1
        elif c in ")]}":
            depth -= 1
            require(depth >= 0, "Hay un paréntesis adicional.")
        elif depth == 0 and c in delimiters:
            parts.append(s[last:i].strip())
            last = i + 1
    require(depth == 0, "Hay un grupo sin cerrar.")
    parts.append(s[last:].strip())
    return parts

FUNCTIONS = {
    "sin": sp.sin, "cos": sp.cos, "tan": sp.tan, "sec": sp.sec, "csc": sp.csc, "cot": sp.cot,
    "asin": sp.asin, "acos": sp.acos, "atan": sp.atan, "acot": sp.acot,
    "sinh": sp.sinh, "cosh": sp.cosh, "tanh": sp.tanh, "ln": sp.log, "log": sp.log,
    "exp": sp.exp, "sqrt": sp.sqrt, "abs": sp.Abs, "Abs": sp.Abs, "erf": sp.erf,
    "erfi": sp.erfi, "Si": sp.Si, "Ci": sp.Ci,
}
ALIASES = {"arcsin": "asin", "arccos": "acos", "arctan": "atan", "arccot": "acot", "sen": "sin", "tg": "tan"}
CONSTANTS = {"pi": sp.pi, "e": sp.E, "E": sp.E, "oo": sp.oo}
VAR = set("abcdefghijklmnopqrstuvwxyz") - {"e"}
MATH_COMMANDS = set(FUNCTIONS) | set(ALIASES) | {"pi", "infty", "oo"}

def math_arg(s,i):
    while i<len(s) and s[i].isspace():i+=1
    if i<len(s) and s[i].isalnum():return s[i],i+1
    return group(s,i)

def normalize(s, depth=0):
    require(depth < 24, "La expresión tiene demasiados niveles.")
    out = []
    i = 0
    # Unicode usual, sin ejecutar ni interpretar cadenas como código.
    s = (s.replace("−", "-").replace("×", "*").replace("÷", "/")
         .replace("·", "*").replace("π", " pi ").replace("∞", " oo ")
         .replace("²", "^2").replace("³", "^3").replace("√", "\\sqrt"))
    while i < len(s):
        c = s[i]
        if c == "\\":
            m = re.match(r"\\([A-Za-z]+|[,;:! ])", s[i:])
            require(m, "Comando LaTeX desconocido.")
            name = m[1]
            i += len(m[0])
            if name in ("frac", "dfrac", "tfrac"):
                a, j = math_arg(s, i)
                b, i = math_arg(s, j)
                out += ["((", normalize(a, depth+1), ")/(", normalize(b, depth+1), "))"]
            elif name == "sqrt":
                while i < len(s) and s[i].isspace():
                    i += 1
                idx = None
                if i < len(s) and s[i] == "[":
                    idx, i = group(s, i, "[", "]")
                a, i = math_arg(s, i)
                if idx is None:
                    out += ["sqrt(", normalize(a, depth+1), ")"]
                else:
                    out += ["root(", normalize(a, depth+1), ",", normalize(idx, depth+1), ")"]
            elif name in ["left", "right", "quad", "qquad", ",", ";", ":", "!", " "]:
                out.append(" ")
            elif name in ["cdot", "times"]:
                out.append("*")
            elif name == "div":
                out.append("/")
            elif name in ("lvert", "rvert", "vert"):
                out.append("|")
            elif name in ("operatorname", "mathrm", "text"):
                a, i = group(s, i)
                require(a in MATH_COMMANDS or re.fullmatch(r"[a-z]", a), "Texto no matemático en la expresión.")
                out.append(" "+a+" ")
            elif name in MATH_COMMANDS:
                out.append(" "+("oo" if name == "infty" else ALIASES.get(name,name))+" ")
            else:
                raise MathProblem("El comando \\"+name+" todavía no se admite en esta expresión.")
        else:
            out.append({"{" : "(", "}" : ")", "[" : "(", "]" : ")"}.get(c, c))
            i += 1
    return "".join(out)

@dataclass
class Expression:
    expr: object
    restrictions: list

class Parser:
    """Analizador de expresiones sin eval, parse_expr ni sympify sobre texto de usuario."""
    TOKEN = re.compile(r"\d+(?:\.\d*)?|\.\d+|[A-Za-z]+|\*\*|[+*/^_(),!|\-]")
    def __init__(self, source, symbols):
        self.symbols = symbols
        self.restrictions = []
        self.t = []
        s = normalize(source).strip()
        require(0 < len(s) <= 2400, "La expresión está vacía o es demasiado grande.")
        i = 0
        while i < len(s):
            if s[i].isspace():
                i += 1
                continue
            m = self.TOKEN.match(s, i)
            require(m, "Símbolo no válido: "+s[i])
            token = m[0]
            if token[0].isdigit() or token[0] == ".":
                require(len(token) <= 28, "Número demasiado largo.")
            self.t.append("^" if token == "**" else token)
            i = m.end()
            require(len(self.t) <= 260, "Expresión demasiado extensa para el cálculo local.")
        self.i = 0
        self.depth = 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else ""

    def take(self):
        a = self.peek()
        self.i += 1
        return a

    def symbol(self, name):
        require(name in VAR, "Variable no admitida: "+name)
        return self.symbols.setdefault(name, sp.Symbol(name, real=True))

    def parse(self):
        ans = self.sum()
        require(not self.peek(), "Hay símbolos sobrantes en la expresión.")
        require(isinstance(ans, sp.Expr), "Se esperaba una expresión matemática.")
        return Expression(ans, self.restrictions)

    def sum(self):
        e = self.product()
        while self.peek() in ("+", "-"):
            op = self.take()
            a = self.product()
            e = sp.Add(e, a if op == "+" else sp.Mul(-1, a, evaluate=False), evaluate=False)
        return e

    def product(self):
        e = self.unary()
        while True:
            t = self.peek()
            if t == "*":
                self.take()
                e = sp.Mul(e, self.unary(), evaluate=False)
            elif t == "/":
                self.take()
                d = self.unary()
                self.restrictions.append(("nz", d))
                e = sp.Mul(e, sp.Pow(d, -1, evaluate=False), evaluate=False)
            elif t and (t == "(" or t[0].isalnum() or t[0] == "."):
                e = sp.Mul(e, self.unary(), evaluate=False)
            else:
                break
        return e

    def unary(self):
        self.depth += 1
        require(self.depth <= 45, "Expresión demasiado anidada.")
        try:
            t = self.peek()
            if t == "+":
                self.take()
                return self.unary()
            if t == "-":
                self.take()
                return sp.Mul(-1, self.unary(), evaluate=False)
            e = self.atom()
            while self.peek() == "!":
                self.take()
                if e.is_number:
                    n = sp.simplify(e)
                    require(n.is_Integer and 0 <= n <= 1000, "Factorial numérico fuera del rango 0…1000.")
                e = sp.factorial(e, evaluate=False)
            if self.peek() == "^":
                self.take()
                b = self.unary()
                bn = sp.simplify(b) if b.is_number else b
                if bn.is_Integer:
                    require(abs(bn) <= 500, "Exponente entero mayor que 500; reduce la expresión.")
                if bn.is_negative:
                    self.restrictions.append(("nz", e))
                if bn.is_Rational and bn.q > 1:
                    # Convención de potencias reales en el intervalo de definición.
                    self.restrictions.append(("gt" if bn < 0 else "ge", e))
                e = sp.Pow(e, b, evaluate=False)
            return e
        finally:
            self.depth -= 1

    def atom(self):
        a = self.take()
        require(a, "Expresión incompleta.")
        if a == "(":
            e = self.sum()
            require(self.take() == ")", "Falta un paréntesis.")
            return e
        if a == "|":
            e = self.sum()
            require(self.take() == "|", "Falta cerrar el valor absoluto.")
            return sp.Abs(e, evaluate=False)
        if a[0].isdigit() or a[0] == ".":
            return sp.Rational(a)
        if a in CONSTANTS:
            return CONSTANTS[a]
        a = ALIASES.get(a,a)
        if a in FUNCTIONS or a == "root":
            power = None
            base = None
            if self.peek() == "_":
                require(a == "log", "Sólo se admite subíndice para la base de logaritmos.")
                self.take()
                base = self.atom()
            if self.peek() == "^":
                self.take()
                power = self.atom()
            if self.peek() == "(":
                self.take()
                x = self.sum()
                y = None
                if self.peek() == ",":
                    self.take()
                    y = self.sum()
                require(self.take() == ")", "Falta cerrar el argumento de una función.")
            else:
                require(self.peek() and re.fullmatch(r"[A-Za-z]+|\d+(?:\.\d+)?",self.peek()),
                        "Escribe el argumento de la función entre paréntesis.")
                x = self.atom()
                y = None
                if self.peek() == "^" and power is None:
                    self.take()
                    x = sp.Pow(x, self.unary(), evaluate=False)
            if a == "root":
                require(y is not None, "Especifica el índice de la raíz.")
                n = sp.simplify(y)
                require(n.is_Integer and 2 <= n <= 20, "El índice debe ser un entero entre 2 y 20.")
                if n % 2 == 0:
                    self.restrictions.append(("ge",x))
                    z = sp.Pow(x, sp.Rational(1,n), evaluate=False)
                else:
                    z = sp.real_root(x,n)
            elif a == "sqrt":
                require(y is None)
                self.restrictions.append(("ge", x))
                z = sp.Pow(x, sp.Rational(1,2), evaluate=False)
            elif a in ("log", "ln"):
                self.restrictions.append(("gt", x))
                b = base if base is not None else y
                if b is not None:
                    self.restrictions += [("gt",b), ("nz",b-1)]
                    z = sp.log(x,evaluate=False)/sp.log(b,evaluate=False)
                else:
                    z = sp.log(x,evaluate=False)
            else:
                require(y is None, "Esta función sólo recibe un argumento.")
                z = FUNCTIONS[a](x, evaluate=False)
            if power is not None:
                z = sp.Pow(z, power, evaluate=False)
            return z
        if a in VAR:
            return self.symbol(a)
        if 1 < len(a) <= 4 and all(c in VAR or c == "e" for c in a):
            return sp.Mul(*[sp.E if c=="e" else self.symbol(c) for c in a],evaluate=False)
        raise MathProblem("Función o variable desconocida: "+a+". Usa notación matemática, no código.")

def parsed(s, symbols):
    return Parser(s,symbols).parse()

def simplify(e):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sp.simplify(e)

def domain(P,x):
    """Dominio real de expresión y restricciones conservadas del texto original."""
    D = sp.S.Reals
    known = True
    try:
        D = continuous_domain(P.expr,x,sp.S.Reals)
    except (NotImplementedError,ValueError,TypeError):
        known = False
    for typ,a in P.restrictions:
        a = simplify(a)
        try:
            if not a.has(x):
                truth = not a.is_zero if typ=="nz" and a.is_zero is not None else a.is_positive if typ=="gt" else a.is_nonnegative if typ=="ge" else None
                if truth is False:
                    return sp.S.EmptySet, True
                if truth is None:
                    known = False
            elif typ == "nz":
                D = sp.Complement(D,sp.solveset(a,x,domain=sp.S.Reals))
            else:
                D = sp.Intersection(D,sp.solve_univariate_inequality(a>0 if typ=="gt" else a>=0,x,relational=False))
        except (NotImplementedError,ValueError,TypeError):
            known = False
    return D, known

def dom_label(P,x):
    D,known = domain(P,x)
    if known:
        return "Dominio real de partida: "+text(D)+"."
    return "Conserva las restricciones del problema original; no fue posible determinar el dominio completo automáticamente."

def require_defined(P,x):
    D,_=domain(P,x)
    require(D != sp.S.EmptySet,"La expresión no tiene dominio real válido para esta operación.")

def choose_var(P,symbols,preferred=None):
    if preferred:
        require(preferred in VAR, "Variable de cálculo no válida.")
        return symbols.setdefault(preferred,sp.Symbol(preferred,real=True))
    f=sorted(P.expr.free_symbols,key=lambda x:x.name)
    if len(f)==1:
        return f[0]
    if "x" in symbols:
        return symbols["x"]
    if len(f)>1:
        raise MathProblem("Indica la variable de cálculo, por ejemplo «respecto de t».")
    return symbols.setdefault("x",sp.Symbol("x",real=True))

def get_bounds(rest):
    m=re.match(r"\s*_\s*",rest)
    if not m:
        return None, None, rest
    low,i=script_arg(rest,m.end())
    m2=re.match(r"\s*\^\s*",rest[i:])
    require(m2,"Falta el límite superior.")
    high,j=script_arg(rest,i+m2.end())
    return low,high,rest[j:]

def notation(source,mode):
    s=source.strip().strip("$").strip().replace("−","-").replace("∫","\\int ").replace("∑","\\sum ").replace("→","\\to ")
    s=re.sub(r"^\\\(|\\\)$","",s).strip()
    s=re.sub(r"^\\\[|\\\]$","",s).strip()
    var=None
    lo=hi=None
    direction="+-"
    order=1
    detected=None
    m=re.search(r"\s+respecto\s+(?:de|a)\s+([a-z])\s*$",s,re.I)
    if m:
        var=m[1].lower()
        s=s[:m.start()]
    m=re.match(r"^(?:calcula(?:r)?\s+)?(integra(?:r)?|deriva(?:r)?|simplifica(?:r)?|factoriza(?:r)?|expande|expandir|resuelve|resolver)\s*:?\s+",s,re.I)
    if m:
        pre=m[1].lower()
        detected="integral" if pre.startswith("integra") else "derivada" if pre.startswith("deriva") else "simplificar" if pre.startswith("simplifica") else "factorizar" if pre.startswith("factoriza") else "expandir" if pre.startswith("expand") else "ecuacion"
        s=s[m.end():].strip()
    if re.match(r"\\int(?![A-Za-z])",s):
        detected="integral"
        s=re.sub(r"^\\int\s*","",s,1)
        lo,hi,s=get_bounds(s)
        m=re.search(r"(?:\\[,;!]|\s)*d\s*([a-z])\s*$",s)
        require(m,"Especifica el diferencial, por ejemplo dx.")
        var=m[1]
        s=s[:m.start()]
    else:
        m=re.match(r"^\\(?:frac|dfrac)\s*\{(d|\\partial)(?:\^\{?(\d+)\}?)?\}\s*\{\s*(?:d|\\partial\s*)([a-z])(?:\^\{?(\d+)\}?)?\s*\}\s*",s)
        if m:
            detected="derivada"
            var=m[3]
            order=int(m[2] or m[4] or 1)
            require(m[2]==m[4] or not m[2] and not m[4],"Los órdenes de la derivada deben coincidir.")
            s=s[m.end():]
        else:
            m=re.match(r"^d\s*/\s*d([a-z])\b\s*",s,re.I)
            if m:
                detected="derivada";var=m[1];s=s[m.end():]
    if re.match(r"^\\lim(?![A-Za-z])",s):
        detected="limite"
        m=re.match(r"^\\lim\s*_\s*",s)
        require(m,"Indica el punto de aproximación.")
        v,j=script_arg(s,m.end())
        u=re.match(r"^\s*([a-z])\s*(?:\\to|\\rightarrow)\s*(.+)$",v)
        require(u,"Usa un límite de la forma x→a.")
        var=u[1];lo=u[2].strip();s=s[j:]
        d=re.search(r"(?:\^\{?([+-])\}?|([+-]))\s*$",lo)
        if d:
            direction=d[1] or d[2];lo=lo[:d.start()]
    if re.match(r"^\\sum(?![A-Za-z])",s):
        detected="serie"
        low,hi,s=get_bounds(re.sub(r"^\\sum\s*","",s,1))
        require(low is not None,"Indica ambos límites de la suma.")
        m=re.match(r"\s*([a-z])\s*=\s*(.+)",low)
        require(m,"Usa un índice de la forma n=1.")
        var=m[1];lo=m[2]
    if s.startswith("\\begin{cases}"):
        detected="ecuacion";s=s.replace("\\begin{cases}","").replace("\\end{cases}","").replace("&","").replace("\\\\",";")
    if re.match(r"^taylor\s*\(",s,re.I): detected="taylor"
    if re.match(r"^(?:det|inv|rref)\s*\(",s,re.I): detected="matriz"
    if "=" in s and detected is None: detected="ecuacion"
    if mode!="auto" and detected and detected!=mode:
        raise MathProblem("La notación del ejercicio no coincide con la operación elegida.")
    op=detected or ("simplificar" if mode=="auto" else mode)
    if op=="integral" and lo is None and hi is None:
        m=re.search(r"(?:\\[,;!]|\s)+d([a-z])\s*$",s)
        if m: var=m[1];s=s[:m.start()]
    require(1<=order<=5,"Se admiten derivadas hasta el quinto orden.")
    return op,s.strip(),var,lo,hi,direction,order

def verified_zero(e):
    try:
        t=sp.trigsimp(sp.cancel(simplify(e)))
        return t == 0 or t.is_zero is True
    except Exception:
        return False

def safe_real_log(F,x):
    # En intervalos reales donde u no es cero, d ln|u|/dx=u'/u.
    if F is None: return F
    return F.replace(lambda e:e.func==sp.log and len(e.args)==1 and e.args[0].has(x) and (e.args[0].is_real is True or (x.is_Dummy and e.args[0]==x)),
                     lambda e:sp.log(sp.Abs(e.args[0])))

def integ_format(f,x):
    return r"\int "+(par(f) if f.is_Add else L(f))+r"\,d"+L(x)

def original_tree(rule,steps,depth=0):
    """Traduce el árbol de reglas reales de SymPy; no inventa procedimientos."""
    if rule is None or len(steps)>=190 or depth>25:
        return
    name=type(rule).__name__
    f=rule.integrand; x=rule.variable
    def I(a=f,v=x): return integ_format(a,v)
    def put(title,desc,formula=""):
        if len(steps)<190: steps.append(step(title,desc,formula))
    def rec(r): integral_tree(r,steps,depth+1)
    def F(r):
        try: return safe_real_log(r.eval(),r.variable)
        except Exception: return None
    def eq():
        y=F(rule)
        return I()+"="+L(y) if y is not None else I()
    if name=="AlternativeRule":
        alts=rule.alternatives
        # AlternativeRule.eval() aplica la primera alternativa con resultado.
        chosen=next((r for r in alts if F(r) is not None and not F(r).has(sp.Integral)),alts[0] if alts else None)
        rec(chosen)
    elif name=="AddRule":
        put("Separar los sumandos","Por linealidad, la integral de una suma es la suma de las integrales.",I()+"="+"+".join(I(r.integrand) for r in rule.substeps))
        for r in rule.substeps: rec(r)
    elif name=="ConstantTimesRule":
        put("Extraer el factor constante","El coeficiente no depende de la variable de integración.",I()+"="+L(rule.constant)+r"\left("+I(rule.other)+r"\right)")
        rec(rule.substep)
    elif name=="URule":
        u=rule.u_var;g=rule.u_func;du=sp.diff(g,x)
        put("Sustitución: elegir la variable","Escoge el argumento interior para el cambio de variable.",L(u)+"="+L(g)+r",\qquad d"+L(u)+"="+L(du)+r"\,d"+L(x))
        put("Transformar la integral","Sustituye el argumento y ajusta el diferencial.",I()+"="+integ_format(rule.substep.integrand,rule.substep.variable))
        rec(rule.substep)
        put("Regresar a la variable original","Reemplaza la variable auxiliar por la expresión inicial.",eq())
    elif name=="PartsRule":
        u=rule.u;dv=rule.dv;v=F(rule.v_step);du=sp.diff(u,x)
        put("Integración por partes: elegir u y dv","Deriva una de las funciones e integra la otra.",r"u="+L(u)+r",\quad dv="+L(dv)+r"\,d"+L(x))
        rec(rule.v_step)
        if v is not None:
            put("Calcular du y v","Deriva u y toma una antiderivada de dv.",r"du="+L(du)+r"\,d"+L(x)+r",\quad v="+L(v))
            put("Aplicar la fórmula de partes",r"Utiliza ∫u dv = uv − ∫v du.",I()+"="+L(u*v)+"-"+integ_format(v*du,x))
        rec(rule.second_step)
        put("Combinar los términos","Resta la integral restante.",eq())
    elif name=="RewriteRule":
        rew=rule.rewritten
        put("Reescribir el integrando","Usa una identidad algebraica, trigonométrica o una descomposición en fracciones parciales válida en el dominio original.",L(f)+"="+L(rew))
        rec(rule.substep)
    elif name=="ReciprocalRule":
        put("Integrar el recíproco","La antiderivada de 1/u es ln|u| cuando u es distinto de cero.",eq())
    elif name=="PowerRule":
        put("Aplicar la regla de potencia","Aumenta el exponente en uno y divide por dicho exponente; la excepción n=−1 corresponde al logaritmo.",eq())
    elif name=="ConstantRule":
        put("Integrar una constante","Multiplica la constante por la variable.",eq())
    elif name=="ExpRule":
        put("Integrar la exponencial","Usa la antiderivada exponencial (y el factor de la cadena cuando corresponda).",eq())
    elif name in ("SinRule","CosRule","TanRule","CotRule","SecRule","CscRule","Sec2Rule","Csc2Rule","SecTanRule","CscCotRule"):
        put("Aplicar una antiderivada trigonométrica","Usa la identidad de integración de la función trigonométrica indicada.",eq())
    elif name in ("ArctanRule","ArcsinRule","ArcsinhRule","ArccoshRule"):
        put("Reconocer una antiderivada especial","Transforma el denominador o radicando a la forma de una función trigonométrica inversa o hiperbólica inversa.",eq())
    elif name=="SqrtQuadraticRule":
        # Caso didáctico de sqrt(a^2-x^2): cambio trigonométrico explícito.
        a=getattr(rule,"a",None);b=getattr(rule,"b",None);c=getattr(rule,"c",None)
        if b==0 and c==-1 and a is not None and a.is_positive:
            A=sp.sqrt(a);th=sp.Symbol("theta",real=True)
            put("Sustitución trigonométrica","Para la raíz de a²−x², usa x=a·sen(θ) dentro del intervalo principal.",L(x)+"="+L(A*sp.sin(th))+r",\quad d"+L(x)+"="+L(A*sp.cos(th))+r"\,d\theta")
            put("Simplificar la raíz","Usa 1−sen²(θ)=cos²(θ), con cos(θ)≥0 en el intervalo elegido.",r"\sqrt{"+L(a-x*x)+"}="+L(A*sp.cos(th)))
            put("Integrar la identidad trigonométrica","Usa cos²(θ)=(1+cos(2θ))/2.",integ_format(a*sp.cos(th)**2,th)+"="+L(a*th/2+a*sp.sin(2*th)/4))
            put("Deshacer la sustitución","Reemplaza θ por arcsen(x/a) y vuelve a la variable original.",eq())
        else:
            put("Radical cuadrático","El método simbólico completa el cuadrado y reconoce una antiderivada de radical cuadrático.",eq())
    elif name=="TrigSubstitutionRule":
        theta=getattr(rule,"theta",None)
        subst=getattr(rule,"func",None)
        if theta is not None and subst is not None:
            try: put("Sustitución trigonométrica","Usa la sustitución propuesta por la regla y su diferencial.",L(x)+"="+L(subst)+r",\quad d"+L(x)+"="+L(sp.diff(subst,theta))+r"\,d"+L(theta))
            except Exception: put("Sustitución trigonométrica","El motor reconoce un cambio trigonométrico.")
        else: put("Sustitución trigonométrica","El motor reconoce un cambio trigonométrico.")
        rec(getattr(rule,"substep",None))
        put("Volver a la variable original","Reemplaza la variable trigonométrica; respeta el dominio del cambio.",eq())
    elif any(t in name for t in ("Erf","EiRule","SiRule","CiRule","LiRule","Fresnel")):
        put("Función especial","El resultado se expresa con una función especial, no necesariamente mediante funciones elementales. Usa su definición y su derivada para comprobarlo.",eq())
    elif name=="DontKnowRule":
        put("Alcance del método manual","El algoritmo no identificó una regla manual completa para este subproblema.",I())
    else:
        sub=getattr(rule,"substep",None)
        many=getattr(rule,"substeps",None)
        if sub is not None: rec(sub)
        if isinstance(many,(tuple,list)):
            for s in many: rec(s)
        put("Aplicar identidad simbólica","SymPy identifica una antiderivada mediante una regla interna; esta regla no tiene un desglose pedagógico completo.",eq())

def par(e):
    return r"\left("+L(e)+r"\right)"

def partial_work(f,x,put):
    if not f.is_rational_function(x):return False
    n,d=sp.fraction(sp.cancel(f))
    if not d.has(x) or (d.free_symbols|n.free_symbols)-{x}:return False
    if sp.degree(d,x)>6:return False
    q,r=sp.div(n,d,x)
    if q:
        put("Dividir antes de descomponer","El grado del numerador alcanza al del denominador. Divide los términos principales y resta cada múltiplo del divisor hasta obtener un resto de grado menor.",L(n)+"="+par(q)+par(d)+"+"+par(r))
        v=n
        for t in sp.Add.make_args(q) if not q.is_Add else q.as_ordered_terms():
            w=sp.expand(v-t*d)
            put("Restar el múltiplo del divisor","El producto elimina el término de mayor grado del dividendo actual.",L(v)+"-"+par(t)+par(d)+"="+L(w))
            v=w
        put("Separar el cociente del resto","Divide la igualdad entre el denominador original.",L(f)+"="+L(q)+r"+\frac{"+L(r)+"}{"+L(d)+"}")
    if r==0:return True
    roots=sp.roots(d,x)
    if sum(roots.values())!=sp.degree(d,x) or not all(z.is_Rational for z in roots):return bool(q)
    if len(roots)<2 and not q:return False
    if sp.degree(d,x)==2:
        a0,b0,c0=sp.Poly(d,x).all_coeffs()
        if b0==0 and a0==1 and c0<0:
            put("Aplicar la diferencia de cuadrados","Ambos términos son cuadrados y están separados por una resta. Multiplicar la suma por la diferencia cancela los términos cruzados.",L(d)+"="+L(x)+"^2-"+par(sp.sqrt(-c0))+r"^2="+par(x-sp.sqrt(-c0))+par(x+sp.sqrt(-c0)))
        else:
            disc=b0*b0-4*a0*c0
            put("Determinar los ceros del divisor","Usa la fórmula cuadrática. Cada raíz aporta un factor lineal y se conserva el coeficiente principal.",L(x)+r"=\frac{-"+par(b0)+r"\pm\sqrt{"+par(b0)+"^2-4"+par(a0)+par(c0)+"}}{2"+par(a0)+r"}=\frac{"+L(-b0)+r"\pm "+L(sp.sqrt(disc))+"}{"+L(2*a0)+"}")
    put("Elegir fracciones parciales","El resto tiene grado menor que el divisor y este se descompone en factores lineales. Al separar los factores obtendremos logaritmos o potencias fáciles de integrar.",L(d)+"="+L(sp.factor(d)))
    put("Conservar las restricciones","Los ceros del denominador quedan excluidos de la fracción original, incluso cuando los usemos después en una identidad polinómica.",r",\quad ".join(L(x)+r"\ne "+L(z) for z in roots))
    terms=[];coeff=[]
    for z,m in roots.items():
        for k in range(1,m+1):
            A=sp.Symbol(chr(65+len(terms)));t=(x-z)**k
            terms.append((A,t,z,k));coeff.append(sp.cancel(d/t))
    put("Asignar los numeradores","A cada factor lineal le corresponde un numerador constante. Para un factor repetido se incluyen todas sus potencias hasta la multiplicidad que aparece en el divisor.",L(r/d)+"="+ "+".join(r"\frac{"+L(a)+"}{"+L(t)+"}" for a,t,_,_ in terms))
    poly=sum(a*b for (a,*_),b in zip(terms,coeff))
    put("Eliminar el denominador común","Multiplica ambos lados por el denominador completo. En cada término se cancela su propio divisor y quedan los demás factores.",L(r)+"="+ "+".join(L(a)+par(sp.factor(b)) for (a,*_),b in zip(terms,coeff)))
    known={}
    for (a,t,z,k),b in zip(terms,coeff):
        if k!=roots[z]:continue
        val=b.subs(x,z);num=r.subs(x,z)
        if len(terms)<=5:
            put("Evaluar en la raíz "+text(z),"Reemplaza la variable en cada factor que quedó después de eliminar denominadores. Los productos con cero se anulan.",L(num)+"="+"+".join(L(t[0])+par(k.subs(x,z)) for t,k in zip(terms,coeff)))
        put("Aislar "+L(a),"La igualdad de polinomios se cumple también en esta raíz. Al sustituirla se anulan los demás términos. Divide por el coeficiente que queda.",L(x)+"="+L(z)+r"\quad\Rightarrow\quad "+L(num)+"="+par(val)+L(a)+r"\quad\Rightarrow\quad "+L(a)+r"=\frac{"+L(num)+"}{"+L(val)+"}="+L(num/val))
        known[a]=num/val
    left=[a for a,*_ in terms if a not in known]
    if left:
        diff=sp.Poly(sp.expand(poly.subs(known)-r),x)
        put("Igualar coeficientes","Para que la diferencia sea cero para todo valor de la variable, el coeficiente de cada potencia debe ser cero.",L(diff.as_expr())+"=0")
        eqs=[c for c in diff.all_coeffs() if c!=0]
        put("Resolver las incógnitas restantes","Las columnas de la matriz siguen el orden de las incógnitas que se muestra aquí.",L(sp.Tuple(*left))+r"\qquad "+r",\quad ".join(L(c)+"=0" for c in eqs))
        M,B=sp.linear_eq_to_matrix(eqs,left)
        put("Construir la matriz aumentada","Cada fila corresponde a una ecuación. La última columna recoge el término independiente.",L(M.row_join(B)))
        rows=[];rref_steps(M.row_join(B),len(left),rows)
        for row in rows:put(row['titulo'],row['explicacion'],row['latex'])
        known.update(sp.solve(eqs,left,dict=True)[0])
    out=sum(known[a]/t for a,t,*_ in terms)
    put("Sustituir los coeficientes","Coloca cada valor en su fracción. Comprueba la suma reduciéndola al denominador común.",L(r/d)+"="+L(out))
    return True

def integral_tree(rule,steps,depth=0,source=None):
    if rule is None:return
    if len(steps)>=175 or depth>25:
        if not any(i['titulo']=='Desarrollo abreviado' for i in steps):
            steps.append(step('Desarrollo abreviado','La expresión es muy extensa. Algunas ramas se resumen para mantener la página fluida.'))
        return
    name=type(rule).__name__;x=rule.variable;f=rule.integrand if source is None else source
    def put(t,d,s=""):
        if len(steps)<190:steps.append(step(t,d,s))
    def I(a=f,v=x):return integ_format(a,v)
    def F(r):return safe_real_log(r.eval(),r.variable)
    def rec(r,s=None):integral_tree(r,steps,depth+1,s)
    if name=='AlternativeRule':
        rec(rule.alternatives[0],f);return
    y=F(rule);X=L(x);dx=r"\,d"+X
    if name=='AddRule':
        put("Usar la linealidad","Los términos están sumados. Podemos integrar cada uno y conservar su signo porque la derivada de una suma se calcula término a término.",I()+"="+r"+".join(r"\left("+I(a.integrand)+r"\right)" for a in rule.substeps))
        for j,a in enumerate(rule.substeps):
            put("Término "+str(j+1),"Trabaja solo con este sumando. Al final reuniremos las primitivas.",I(a.integrand))
            rec(a)
        put("Reunir las primitivas","Suma los resultados con sus signos, quita los paréntesis y reduce los términos semejantes.","+".join(par(F(a)) for a in rule.substeps)+"="+L(y))
    elif name=='ConstantTimesRule':
        c=rule.constant;h=rule.other
        if sp.cancel(f-c*h)!=0:h=sp.cancel(f/c)
        if sp.cancel(rule.substep.integrand-h)!=0:
            put("Preparar el diferencial","Para obtener el factor que exige la derivada interior, multiplica dentro y compensa fuera con el factor inverso. El producto no cambia.",L(f)+"="+par(c)+par(h))
        put("Sacar la constante","Este número multiplica a todo el integrando y no depende de la variable. Lo conservamos fuera hasta terminar la integral.",I()+"="+par(c)+r"\left["+I(h)+r"\right]")
        rec(rule.substep,h)
        inner=F(rule.substep)
        if inner.is_Add and len(inner.args)<=6:
            put("Distribuir el factor","Multiplica cada sumando por la constante que quedó fuera. Conserva los signos dentro de los paréntesis.",par(c)+par(inner)+"="+"+".join(par(c)+par(v) for v in inner.as_ordered_terms()))
        elif inner.is_Mul and inner.as_coeff_Mul()[0]!=1:
            k,w=inner.as_coeff_Mul()
            put("Agrupar los coeficientes","Reúne los factores numéricos antes de multiplicar por la parte variable.",par(c)+par(k)+par(w)+"="+par(c*k)+par(w))
        put("Recuperar el factor exterior","Multiplica la primitiva por el coeficiente reservado. Multiplica los numeradores y denominadores y cancela factores comunes cuando los haya.",par(c)+r"\cdot "+par(F(rule.substep))+"="+L(y))
    elif name=='URule':
        g=rule.u_func;u=rule.u_var;U=L(u);d=sp.diff(g,x);h=rule.substep.integrand
        put("Elegir sustitución","La expresión interior aparece dentro de otra función. Su derivada permite absorber parte del integrando y escribir lo restante en una sola variable. Es la regla de la cadena en sentido inverso.",U+"="+L(g))
        put("Derivar la expresión interior","Deriva cada término. Los términos constantes desaparecen y para una potencia se multiplica por el exponente y se le resta uno.",r"\frac{d"+U+"}{d"+X+"}="+r"\frac{d}{d"+X+"}"+par(g)+"="+L(d))
        if g.is_polynomial(x) and 1<sp.degree(g,x)<=10:
            raw=[]
            for (k,),c in sp.Poly(g,x).terms():
                raw.append(par(c)+r"\cdot "+str(k)+X+"^{"+str(k-1)+"}" if k>1 else L(c) if k==1 else "0")
            put("Desarrollar la derivada término a término","Baja el exponente, conserva el coeficiente y resta uno al exponente. El término independiente aporta cero.","+".join(raw)+"="+L(d))
        put("Formar el diferencial","Multiplica la igualdad por el diferencial de la variable original. Identifica el bloque completo que vas a reemplazar.","d"+U+"="+L(d)+dx)
        rest=h.subs(u,g)
        if not verified_zero(f-rest*d):
            put("Cambio condicionado","No se pudo certificar la equivalencia del cambio en todo el dominio. Se muestra la primitiva simbólica sin afirmar pasos algebraicos inciertos.",I()+"="+L(y))
            return
        if d.is_Mul and d.as_coeff_Mul()[0]!=1:
            k,w=d.as_coeff_Mul()
            put("Despejar el bloque diferencial","Divide ambos miembros por el coeficiente de la derivada. El factor inverso no desaparece al cambiar de variable.",L(w)+dx+r"=\frac{d"+U+"}{"+L(k)+"}="+par(1/k)+"d"+U)
        put("Separar el factor necesario","Divide el integrando por la derivada interior para identificar el factor restante. La siguiente multiplicación permite verificar la separación sin dividir en los ceros de la derivada.",L(f)+"="+par(rest)+r"\cdot "+par(d))
        put("Cambiar todas las apariciones","El bloque marcado se convierte en el nuevo diferencial. El resto se escribe en la variable auxiliar.",r"\int "+par(rest)+r"\underbrace{"+L(d)+dx+"}_{d"+U+"}="+I(h,u))
        rec(rule.substep)
        put("Deshacer el cambio","Ya se integró respecto de la variable auxiliar. Sustituye su definición en la primitiva, sin volver a multiplicar por la derivada.",L(F(rule.substep))+r"\quad\xrightarrow{"+U+"="+L(g)+r"}\quad "+L(y))
    elif name=='PartsRule':
        a=rule.u;b=rule.dv;v=F(rule.v_step);d=sp.diff(a,x)
        why="El factor polinómico pierde un grado al derivarlo." if a.is_polynomial(x) else "La derivada del logaritmo elimina el logaritmo." if a.func==sp.log else "Al derivar el primer factor y tomar una primitiva del segundo se obtiene una integral que podemos resolver."
        put("Elegir integración por partes",why+" Se aprovecha la derivada de un producto. Si aparece una sola función, el segundo factor puede ser 1.",L(f)+"="+par(a)+par(b))
        put("Deducir la fórmula","Integra la regla del producto y pasa la integral de v du al otro lado. De ahí viene el signo menos.",r"d(uv)=u\,dv+v\,du\quad\Rightarrow\quad\int u\,dv=uv-\int v\,du")
        put("Asignar los factores","Elige como u el factor que vas a derivar y agrupa el otro junto al diferencial.",r"u="+L(a)+r",\qquad dv="+L(b)+dx)
        put("Obtener du","Deriva únicamente el primer factor y conserva el diferencial.",r"du=\frac{d}{d"+X+"}"+par(a)+dx+"="+L(d)+dx)
        put("Obtener v","Integra el segundo factor. Basta elegir una primitiva, pues la constante global se añade al final de una integral indefinida.",r"v="+I(b))
        rec(rule.v_step)
        put("Sustituir antes de simplificar","Forma el producto uv. En la integral que se resta multiplica v por la derivada de u.",I()+"="+par(a)+par(v)+r"-\int "+par(v)+par(d)+dx)
        put("Simplificar los productos","Multiplica los factores y conserva el signo menos delante de toda la integral restante.",L(a*v)+"-"+I(v*d))
        rec(rule.second_step)
        z=F(rule.second_step)
        put("Distribuir el signo menos","Resta toda la primitiva obtenida. Al quitar el paréntesis cambia el signo de cada sumando interior.",L(a*v)+"-"+par(z)+"="+L(y))
    elif name=='CyclicPartsRule':
        put("Reconocer un ciclo","Al derivar el seno o el coseno se alternan ambas funciones, y la exponencial conserva su forma al integrarla. Llamaremos I a la integral para poder despejarla cuando reaparezca.","I="+I())
        total=sp.S.Zero
        for j,r in enumerate(rule.parts_rules):
            v=F(r.v_step);d=sp.diff(r.u,x)
            put("Aplicar partes por "+str(j+1)+".ª vez","Usa la función trigonométrica como u y la exponencial como parte de dv. Deriva la primera e integra la segunda.", "u="+L(r.u)+r",\quad dv="+L(r.dv)+dx+r",\quad du="+L(d)+dx+r",\quad v="+L(v))
            put("Reemplazar en la fórmula","Resta la integral del producto de v por la derivada de u.",I(r.u*r.dv)+"="+par(r.u)+par(v)+"-"+I(v*d))
            total+=(-1)**j*r.u*v
            put("Sustituir en la integral inicial","Conserva el signo que precedía a la integral sustituida y distribúyelo sobre los dos términos.", "I="+L(total)+("+" if j%2 else "-")+I(v*d))
        c=rule.coefficient
        put("Reconocer la integral inicial","La integral restante es un múltiplo de I. Pasa ese múltiplo al primer miembro y saca I como factor común.", "I="+L(total)+"+"+par(c)+r"I\quad\Rightarrow\quad (1-"+par(c)+")I="+L(total))
        put("Despejar la integral","Divide los dos miembros por el coeficiente de I y distribuye el denominador.",r"I=\frac{"+L(total)+"}{"+L(1-c)+"}="+L(y))
    elif name=='ArctanRule' and (rule.c/rule.b).is_positive:
        a,b,c=rule.a,rule.b,rule.c;k=sp.sqrt(c/b);t=sp.Symbol('t' if X!='t' else 's',real=True);T=L(t)
        put("Buscar la forma de la arcotangente","La suma de un cuadrado y una constante positiva en el denominador sugiere la derivada de la arcotangente. Necesitamos dejar un 1 como término independiente.",r"\frac{d}{d"+T+r"}\arctan("+T+r")=\frac{1}{1+"+T+"^2}")
        put("Factorizar el término independiente","Divide ambos términos del denominador por la constante y escríbela como factor exterior.",L(b*x*x+c)+"="+par(c)+r"\left[1+\left(\frac{"+X+"}{"+L(k)+r"}\right)^2\right]")
        put("Ajustar la escala","El nuevo argumento debe ser la raíz del término cuadrático normalizado. Despeja la variable y deriva.",T+"="+L(x/k)+r",\quad "+X+"="+L(k*t)+r",\quad d"+X+"="+L(k)+"\\,d"+T)
        put("Reunir los factores","El numerador se multiplica por el factor del diferencial y se divide por la constante extraída del denominador.",I()+"="+r"\frac{"+par(a)+par(k)+"}{"+L(c)+"}"+I(1/(1+t*t),t))
        put("Integrar y deshacer el cambio","Aplica la identidad inicial y sustituye el argumento por su expresión original.",L(a*k/c*sp.atan(t))+"\\quad\\longrightarrow\\quad "+L(y))
    elif name=='PowerRule':
        n=rule.exp
        put("Reconocer la potencia","La base es la variable y el exponente es constante. Para invertir la derivada de una potencia aumentamos el exponente en una unidad. Esta regla exige que el nuevo exponente sea distinto de cero.",L(f)+"="+X+"^{"+L(n)+"}")
        put("Calcular el nuevo exponente","Suma uno antes de dividir. Si el exponente es fraccionario, usa el mismo denominador.", "n+1="+par(n)+"+1="+L(n+1))
        if n.is_Rational and n.q!=1:
            put("Mostrar la suma de fracciones","Expresa la unidad con el mismo denominador y suma los numeradores.",L(n)+r"+\frac{"+str(n.q)+"}{"+str(n.q)+r"}=\frac{"+str(n.p)+"+"+str(n.q)+"}{"+str(n.q)+"}="+L(n+1))
        put("Dividir para compensar la derivada","Al derivar, el nuevo exponente bajaría como factor. Dividir por ese mismo número lo cancela.",I()+r"=\frac{"+X+"^{"+L(n+1)+"}}{"+L(n+1)+"}="+L(y))
        if n.is_Rational and n.q!=1:
            put("Invertir el divisor","Dividir por una fracción equivale a multiplicar por su recíproco.",r"\frac{"+X+"^{"+L(n+1)+"}}{"+L(n+1)+"}="+par(1/(n+1))+r"\cdot "+par(x**(n+1))+"="+L(y))
    elif name=='ReciprocalRule':
        base=rule.base
        put("Reconocer el caso logarítmico","El exponente es −1. Sumar uno daría cero y la regla de potencia exigiría dividir entre cero.",L(f)+"="+par(base)+"^{-1}")
        put("Aplicar la derivada del logaritmo","La derivada del denominador es uno. El valor absoluto permite trabajar tanto en intervalos positivos como negativos sin incluir los ceros.",r"\frac{d}{d"+X+r"}\ln\left|"+L(base)+r"\right|=\frac{"+L(sp.diff(base,x))+"}{"+L(base)+"}")
        put("Leer la identidad al revés","La función cuya derivada acabamos de reconocer es una primitiva.",I()+"="+L(y))
    elif name=='RewriteRule':
        h=rule.rewritten
        if partial_work(f,x,put):put("Preparar la integración","Agrupa las constantes comunes para integrar las fracciones por separado.",L(f)+"="+L(h))
        elif f.is_Pow and f.exp==2 and f.base.func in (sp.sin,sp.cos):
            a=f.base.args[0]
            put("Reducir la potencia trigonométrica","La fórmula del ángulo doble permite eliminar el cuadrado. Despeja la potencia y divide entre dos.",r"\cos(2t)=1-2\sin^2(t)=2\cos^2(t)-1")
            put("Sustituir el ángulo","Distribuye la división entre dos para obtener una constante y una función trigonométrica.",L(f)+"="+L(h))
        else:
            put("Transformar antes de integrar","Se busca una forma con términos más simples. La igualdad se usa dentro del dominio de la expresión original.",L(f)+"="+L(h))
        rec(rule.substep)
    elif name=='SqrtQuadraticRule' and rule.b==0 and rule.c==-1 and rule.a.is_positive:
        a=rule.a;A=sp.sqrt(a);T=sp.Symbol('theta',real=True)
        put("Elegir sustitución trigonométrica","Una diferencia de cuadrados bajo la raíz sugiere usar el seno. Así la identidad pitagórica convertirá el radicando en un cuadrado perfecto.",L(a)+"="+par(A)+"^2"+r",\qquad 1-\sin^2\theta=\cos^2\theta")
        put("Elegir el intervalo","En este intervalo el seno tiene inversa y el coseno es no negativo. Esto permite extraer la raíz sin cambiar de signo.",X+"="+L(A*sp.sin(T))+r",\qquad -\pi/2\leq\theta\leq\pi/2")
        put("Derivar el cambio","La constante se conserva y la derivada del seno es el coseno.","d"+X+"="+L(A*sp.cos(T))+r"\,d\theta")
        put("Elevar al cuadrado y factorizar","Eleva ambos factores al cuadrado y saca el factor común.",L(a-x*x)+"="+L(a)+"-"+L(a*sp.sin(T)**2)+"="+L(a)+r"(1-\sin^2\theta)")
        put("Extraer la raíz","La raíz de un cuadrado es su valor absoluto. El intervalo elegido permite eliminarlo.",r"\sqrt{"+L(a*sp.cos(T)**2)+"}="+L(A)+r"|\cos\theta|="+L(A*sp.cos(T)))
        put("Multiplicar por el diferencial","Aparecen dos factores iguales, uno de la raíz y otro del diferencial.",r"\int "+par(A*sp.cos(T))+par(A*sp.cos(T))+r"\,d\theta="+I(a*sp.cos(T)**2,T))
        put("Reducir el cuadrado","Despeja el cuadrado del coseno de la identidad del ángulo doble.",r"\cos(2\theta)=2\cos^2\theta-1\quad\Rightarrow\quad\cos^2\theta=\frac{1+\cos(2\theta)}2")
        put("Separar los sumandos","Extrae la constante y aplica linealidad.",L(a/2)+r"\left[\int 1\,d\theta+\int\cos(2\theta)\,d\theta\right]")
        put("Compensar la derivada del ángulo","Al derivar el seno del doble del ángulo aparece un 2. Divide entre 2 para cancelarlo.",r"\int\cos(2\theta)\,d\theta=\frac{\sin(2\theta)}{2}")
        put("Distribuir la constante","Multiplica ambos términos por el coeficiente exterior.",L(a/2)+r"\left(\theta+\frac{\sin(2\theta)}2\right)="+L(a*T/2+a*sp.sin(2*T)/4))
        put("Recuperar el ángulo","Despeja el seno, aplica su inversa y usa la raíz que ya simplificamos.",r"\theta="+L(sp.asin(x/A))+r",\quad\sin\theta="+L(x/A)+r",\quad\cos\theta="+L(sp.sqrt(a-x*x)/A))
        put("Eliminar el ángulo doble","Sustituye seno y coseno. El producto de los dos denominadores cancela el cuadrado de la constante.",r"\sin(2\theta)=2\sin\theta\cos\theta=2"+par(x/A)+par(sp.sqrt(a-x*x)/A))
        put("Simplificar la primitiva","Sustituye los dos resultados anteriores y reduce los coeficientes.",par(a/2)+par(sp.asin(x/A))+"+"+par(a/4)+r"\cdot 2"+par(x/A)+par(sp.sqrt(a-x*x)/A)+"="+L(y))
    elif name in ('SinRule','CosRule','ExpRule','ConstantRule','ArctanRule','ArcsinRule','Sec2Rule','Csc2Rule'):
        why={'SinRule':'La derivada del coseno es el negativo del seno. Al anteponer otro signo menos, ambos signos se cancelan.','CosRule':'La derivada del seno es el coseno. Por eso elegimos el seno como primitiva.','ExpRule':'Al derivar una exponencial natural de argumento lineal aparece la pendiente del argumento. La primitiva compensa ese factor.','ConstantRule':'El integrando no cambia con la variable. Multiplicarlo por la variable produce una función lineal cuya pendiente es la constante original.','ArctanRule':'Un denominador con suma de cuadrados se puede normalizar a la forma 1 + t², que corresponde a la derivada del arcotangente.','ArcsinRule':'Una raíz de la forma √(1 − t²) en el denominador sugiere la derivada del arcoseno.'}.get(name,'Busca la función trigonométrica cuya derivada reproduce este integrando.')
        put("Reconocer una derivada conocida",why,r"\frac{d}{d"+X+"}"+par(y)+"="+L(f))
        put("Tomar la primitiva","Lee la identidad anterior de derecha a izquierda para realizar la integración.",I()+"="+L(y))
    else:
        original_tree(rule,steps,depth)

def algebra_inicio(expr,f,x,steps):
    if not expr.is_rational_function(x):return
    n,d=sp.fraction(expr)
    if not d.has(x) or (n.free_symbols|d.free_symbols)-{x}:return
    n,d=sp.expand(n),sp.expand(d)
    if not (n.is_polynomial(x) and d.is_polynomial(x)) or max(sp.degree(n,x),sp.degree(d,x))>9:return
    common=sp.gcd(n,d)
    if not common.has(x):return
    a,b=sp.cancel(n/common),sp.cancel(d/common)
    steps.append(step("Buscar factores comunes","Factoriza ambos polinomios antes de dividir. Solo se pueden cancelar factores que multipliquen a todo el numerador y a todo el denominador.",L(n)+"="+par(common)+par(a)+r",\qquad "+L(d)+"="+par(common)+par(b)))
    steps.append(step("Cancelar sin perder el dominio","El factor común dividido por sí mismo vale uno únicamente donde es distinto de cero. Conserva esa restricción también en la primitiva.",r"\frac{"+par(common)+par(a)+"}{"+par(common)+par(b)+"}="+L(f)+r",\quad "+L(common)+r"\ne 0"))

def antiderivative(P,x):
    f=simplify(P.expr)
    steps=[]
    tree=None
    raw=None
    try:
        tree=integral_steps(f,x)
        raw=tree.eval()
        if raw is not None and not raw.has(sp.Integral):
            try:
                try:algebra_inicio(P.expr,f,x,steps)
                except (TypeError,ValueError,sp.PolynomialError):pass
                if not steps and L(P.expr)!=L(f) and P.expr!=f and not (P.expr.is_Mul and sp.S.One in P.expr.args):
                    steps.append(step("Preparar el integrando","Simplifica los productos, signos o cocientes antes de buscar una regla. Mantén todas las restricciones de la expresión inicial.",L(P.expr)+"="+L(f)))
                integral_tree(tree,steps)
            except Exception:
                steps=[step("Desarrollo parcial","No se pudo desglosar esta combinación de reglas. Se conserva el cálculo simbólico.",integ_format(f,x)+"="+L(raw))]
        else:
            raw=None
    except Exception:
        raw=None;steps=[]
    if raw is None:
        raw=sp.integrate(f,x)
        steps=[step("Cálculo simbólico","No se encontró un procedimiento manual completo. El motor intenta una integración simbólica; no se inventan los pasos que faltan.",integ_format(f,x)+"="+L(raw))]
    if raw.has(sp.Integral):
        return raw,steps,False,"El motor no encontró una antiderivada explícita."
    F=safe_real_log(raw,x)
    checked=verified_zero(sp.diff(F,x)-f)
    if not checked and F!=raw and verified_zero(sp.diff(raw,x)-f):
        checked=True
    return F,steps,checked,("La derivación simbólica recupera el integrando en sus intervalos de definición." if checked else "No se pudo certificar simbólicamente toda la identidad; revisa el resultado y sus condiciones.")

def finite(a):
    return a.is_finite is True and not a.has(sp.nan,sp.zoo,sp.oo,-sp.oo)

def exact_limit(F,x,a,d):
    if not a.is_infinite:
        return sp.limit(F,x,a,dir=d)
    return sp.limit(F,x,a)

def solve_integral(P,x,lo,hi,symbols):
    require_defined(P,x)
    f=simplify(P.expr)
    F,steps,checked,check=antiderivative(P,x)
    if lo is None and hi is None:
        if F.has(sp.Integral):
            return result(integ_format(P.expr,x),"Integración simbólica",steps,L(F),"No se encontró una antiderivada explícita.",check,"no_resuelto")
        steps.append(step("Añadir la constante de integración","La derivada de cualquier constante es cero. Por eso todas las primitivas de un mismo intervalo difieren en una constante. Las constantes de los pasos anteriores se reúnen en una sola.",L(F)+"+C"))
        if checked:
            if F.is_Add and len(F.args)<=10:
                terms=F.as_ordered_terms()
                parts=[sp.diff(t,x) for t in terms]
                steps.append(step("Derivar cada término para comprobar","Aplica linealidad. Los signos se conservan dentro de cada término y la constante desaparece.", "+".join(r"\frac{d}{d"+L(x)+"}"+par(t) for t in terms)+"="+ "+".join(par(t) for t in parts)))
                if any(t.is_Mul and len([v for v in t.args if v.has(x)])==2 for t in terms):
                    for t in terms:
                        c,h=t.as_independent(x,as_Add=False)
                        if h.is_Mul and len(h.args)==2:
                            a,b=h.args
                            steps.append(step("Desarrollar la regla del producto","Deriva el primer factor y conserva el segundo. Luego conserva el primero y deriva el segundo. El coeficiente multiplica a ambos.",r"\frac{d}{d"+L(x)+"}"+par(t)+"="+par(c)+r"\left["+par(sp.diff(a,x))+par(b)+"+"+par(a)+par(sp.diff(b,x))+r"\right]"))
            steps.append(step("Comprobar derivando","Deriva la antiderivada obtenida para recuperar el integrando.",r"\frac{d}{d"+L(x)+r"}\left("+L(F)+r"\right)="+L(f)))
        return result(integ_format(P.expr,x),"Integración simbólica y reglas de integración",steps,L(F)+"+C","Antiderivada simbólica." if checked else "Antiderivada candidata; requiere revisión.",check+" "+dom_label(P,x),"verificado" if checked else "condicionado")
    require(lo is not None and hi is not None,"Indica ambos límites de integración.")
    a=simplify(parsed(lo,symbols).expr);b=simplify(parsed(hi,symbols).expr)
    require(not a.free_symbols and not b.free_symbols and (a.is_extended_real is True) and (b.is_extended_real is True),"Los límites deben ser números reales o infinito.")
    orig_a,orig_b=a,b
    problem=r"\int_{"+L(a)+"}^{"+L(b)+"} "+L(P.expr)+r"\,d"+L(x)
    if a==b:
        require(a.is_finite is True,"No se admite un intervalo de extremos infinitos iguales.")
        D,known=domain(P,x)
        require(D.contains(a)==True,"El integrando no está definido en el extremo.")
        return result(problem,"Intervalo de longitud cero",[step("Comparar extremos","Si los extremos son iguales y el integrando está definido, la integral es cero.")],"0","Integral de intervalo nulo.","Los límites de integración coinciden.","verificado")
    reversed_=bool(a>b)
    if reversed_: a,b=b,a
    D,known=domain(P,x)
    interval=sp.Interval(a,b)
    if not known:
        steps.append(step("Advertencia sobre el dominio","No se pudo certificar el dominio completo. Se evita afirmar convergencia sin comprobar posibles singularidades."))
        return result(problem,"Integral definida, dominio no certificado",steps,L(sp.Integral(f,(x,orig_a,orig_b))),"No se ha determinado la convergencia con seguridad.","No se calculó un valor definitivo porque el dominio real no pudo certificarse.","no_resuelto")
    holes=sp.Complement(interval,D)
    # Intervalos excluidos de medida positiva invalidan una integral real sobre todo el intervalo.
    if holes.has(sp.Interval) and holes!=sp.S.EmptySet:
        return result(problem,"Análisis del dominio",steps+[step("Revisar intervalo","El integrando no es real o no está definido en una parte del intervalo.",L(holes))],r"\text{No definida en }\mathbb{R}","No existe una integral real ordinaria sobre todo el intervalo.","Hay un subintervalo fuera del dominio real.","no_resuelto")
    if holes==sp.S.EmptySet: points=[]
    elif isinstance(holes,sp.FiniteSet): points=list(holes)
    else:
        return result(problem,"Análisis de singularidades",steps+[step("Revisar posibles singularidades","No se pudieron aislar todos los puntos excluidos del dominio.",L(holes))],L(sp.Integral(f,(x,orig_a,orig_b))),"Convergencia no determinada.","No se afirma un valor principal ni una integral convergente.","no_resuelto")
    interior=[p for p in points if p!=a and p!=b]
    interior.sort(key=lambda k:float(k.evalf()))
    if F.has(sp.Integral) or not checked:
        # Una integral propia y continua puede evaluarse simbólicamente sin antiderivada.
        if not points and a.is_finite and b.is_finite:
            val=sp.integrate(f,(x,orig_a,orig_b))
            if not val.has(sp.Integral) and finite(val):
                steps.append(step("Evaluación simbolica","El intervalo es continuo; SymPy calcula la integral definida.",problem+"="+L(val)))
                return result(problem,"Integración definida simbólica",steps,L(val),"Valor simbólico de la integral.","Dominio continuo comprobado; no se dispone de una comprobación independiente mediante antiderivada.","condicionado")
        return result(problem,"Integración definida",steps,L(sp.Integral(f,(x,orig_a,orig_b))),"No se pudo certificar la integral definida.","No se encontró una antiderivada comprobada suficiente para evaluar los extremos.","no_resuelto")
    # Una antiderivada puede introducir saltos de rama artificiales.
    try:
        FD=continuous_domain(F,x,sp.S.Reals)
        Fholes=sp.Complement(interval,FD)
        if Fholes!=sp.S.EmptySet and not isinstance(Fholes,sp.FiniteSet):
            raise NotImplementedError
        extra=set(Fholes) if isinstance(Fholes,sp.FiniteSet) else set()
        interior=sorted(set(interior)|{p for p in extra if p!=a and p!=b},key=lambda k:float(k.evalf()))
    except (NotImplementedError,ValueError,TypeError):
        if not points and a.is_finite and b.is_finite:
            val=sp.integrate(f,(x,orig_a,orig_b))
            if not val.has(sp.Integral) and finite(val) and val.is_real is True:
                return result(problem,"Integración definida simbólica",steps+[step("Evaluación simbólica","El integrando es continuo; se evalúa directamente para evitar posibles saltos de rama de la antiderivada.",problem+"="+L(val))],L(val),"Valor simbólico de la integral.","No se certificó la continuidad de la antiderivada; el cálculo definido se realizó directamente.", "condicionado")
        return result(problem,"Análisis de continuidad",steps,L(sp.Integral(f,(x,orig_a,orig_b))),"No se pudo determinar la continuidad de la antiderivada.","No se afirma convergencia sin comprobar cada tramo.", "no_resuelto")
    split=[a]+interior+[b]
    if points or extra or a.is_infinite or b.is_infinite:
        steps.append(step("Integral impropia: separar intervalos","Evalúa los límites de cada tramo por separado. Una divergencia no se cancela con otra.",r",\quad ".join(L(t) for t in split)))
    else:
        steps.append(step("Teorema fundamental del cálculo","El integrando es continuo en el intervalo. Evalúa la antiderivada en ambos extremos.",r"F(b)-F(a)"))
    values=[]
    for l,h in zip(split,split[1:]):
        low=F.subs(x,l) if l.is_finite and D.contains(l)==True and FD.contains(l)==True else None
        high=F.subs(x,h) if h.is_finite and D.contains(h)==True and FD.contains(h)==True else None
        if low is None or not finite(low): low=exact_limit(F,x,l,"+")
        if high is None or not finite(high): high=exact_limit(F,x,h,"-")
        for point,value,side,label in [(h,high,"-","superior"),(l,low,"+","inferior")]:
            if point.is_finite and D.contains(point)==True and FD.contains(point)==True and finite(F.subs(x,point)):
                token=sp.Symbol("ZZMARK")
                rep=L(F.xreplace({x:token})).replace("ZZMARK",par(point))
                steps.append(step("Evaluar el extremo "+label,"Sustituye cada aparición de la variable por el extremo entre paréntesis. Calcula primero las potencias, después los productos y al final las sumas.",r"F"+par(point)+"="+rep+"="+L(value)))
            else:
                limit=L(point) if point.is_infinite else par(point)+"^{"+side+"}"
                steps.append(step("Tomar el límite "+label,"La sustitución directa no es válida en este extremo. Aproxima desde el interior del tramo y analiza este límite por separado.",r"\lim_{"+L(x)+r"\to "+limit+"}"+L(F)+"="+L(value)))
        if not finite(low) or not finite(high):
            divergent=(low in (sp.oo,-sp.oo,sp.zoo) or high in (sp.oo,-sp.oo,sp.zoo))
            steps.append(step("Comprobar los límites","Al menos un límite es infinito o no existe. No se utiliza el valor principal de Cauchy como si fuera la integral ordinaria.",L(high)+"-"+par(low)))
            return result(problem,"Integral impropia",steps,r"\text{Divergente}" if divergent else r"\text{Convergencia no determinada}","Integral impropia divergente." if divergent else "No se pudo determinar la convergencia.","Los tramos deben converger individualmente.","verificado" if divergent else "no_resuelto")
        val=simplify(high-low)
        if val.is_real is not True:
            return result(problem,"Análisis de continuidad",steps,L(sp.Integral(f,(x,orig_a,orig_b))),"No se certificó un valor real del tramo.","Se evita presentar un resultado condicionado por ramas complejas como una integral real.", "no_resuelto")
        if high.is_Rational and low.is_Rational and (high.q!=low.q):
            m=sp.ilcm(high.q,low.q)
            steps.append(step("Igualar denominadores","Usa el mínimo común múltiplo y multiplica cada numerador por el mismo factor que su denominador. Resta los numeradores conservando los signos.",L(high)+"-"+par(low)+r"=\frac{"+L(m*high)+"-"+par(m*low)+"}{"+L(m)+"}="+L(val)))
        values.append(val)
        steps.append(step("Evaluar el tramo","Resta los valores de la antiderivada; si un extremo es impropio, usa su límite lateral.",L(high)+"-"+r"\left("+L(low)+r"\right)="+L(val)))
    ans=simplify(sum(values)*(-1 if reversed_ else 1))
    if len(values)>1:steps.append(step("Sumar los tramos","Ya se comprobó que cada tramo converge por separado. Suma sus contribuciones antes de ajustar la orientación.","+".join(par(v) for v in values)+"="+L(simplify(sum(values)))))
    if reversed_: steps.append(step("Invertir el signo","Se intercambiaron los límites: invierte el signo del resultado.",L(ans)))
    return result(problem,"Teorema fundamental y análisis de dominio",steps,L(ans),"Valor exacto de la integral definida, sin +C.","Se comprobó la antiderivada y la continuidad o los límites laterales de cada tramo.","verificado")

def derivative_tree(e,x,steps,depth=0):
    if depth>12 or len(steps)>=24: return
    def put(title,desc):
        a=sp.diff(e,x)
        steps.append(step(title,desc,r"\frac{d}{d"+L(x)+r"}\left("+L(e)+r"\right)="+L(a)))
    if not e.has(x):
        put("Derivar una constante","No depende de la variable elegida; su derivada es cero.")
    elif e==x:
        put("Derivar la variable","La derivada de la propia variable es uno.")
    elif e.is_Add:
        put("Linealidad","Deriva cada término de la suma y conserva los signos.")
        for a in e.args: derivative_tree(a,x,steps,depth+1)
    elif e.is_Mul:
        n,d=sp.fraction(e)
        if d.has(x):
            put("Regla del cociente","Deriva numerador y denominador; usa (u′v−uv′)/v², con denominador no nulo.")
            derivative_tree(n,x,steps,depth+1);derivative_tree(d,x,steps,depth+1)
        else:
            independent,dependent=e.as_independent(x,as_Add=False)
            if independent!=1 and dependent!=e:
                put("Factor constante","Conserva el coeficiente independiente de la variable.")
                derivative_tree(dependent,x,steps,depth+1)
            else:
                put("Regla del producto","Deriva un factor cada vez y conserva los demás; suma los términos.")
                for a in e.args: derivative_tree(a,x,steps,depth+1)
    elif e.is_Pow:
        p,q=e.args
        if not q.has(x): put("Regla de la potencia y cadena","Aplica n·u^(n−1)·u′, donde u es la base.");derivative_tree(p,x,steps,depth+1)
        elif not p.has(x): put("Derivación exponencial","Deriva el exponente y multiplica por la exponencial y el logaritmo de la base.");derivative_tree(q,x,steps,depth+1)
        else:
            put("Derivación logarítmica","Cuando la base y el exponente varían, usa (u^v)′=u^v(v′ln u+vu′/u) en el dominio donde se admite el logaritmo.")
            derivative_tree(p,x,steps,depth+1);derivative_tree(q,x,steps,depth+1)
    elif e.is_Function:
        f=e.func
        if f in (sp.sin,sp.cos,sp.tan,sp.sec,sp.csc,sp.cot): desc="Usa la derivada de la función trigonométrica exterior y la regla de la cadena."
        elif f==sp.log: desc="Usa (ln u)′=u′/u en el dominio real definido."
        elif f==sp.exp: desc="Usa (e^u)′=e^u·u′."
        else: desc="Deriva la función exterior y multiplica por la derivada del argumento cuando corresponda."
        put("Regla de la cadena",desc)
        for a in e.args:
            if a.has(x) and a!=x: derivative_tree(a,x,steps,depth+1)
    else: put("Derivación simbólica","Aplica la identidad simbólica correspondiente a la expresión.")

def solve_derivative(P,x,order):
    require_defined(P,x)
    e=simplify(P.expr)
    f=e
    steps=[]
    for i in range(order):
        if order>1: steps.append(step("Orden "+str(i+1),"Deriva el resultado del orden anterior.",L(f)))
        derivative_tree(f,x,steps)
        f=sp.diff(f,x)
        if len(steps)>32: steps=steps[:32]
    ans=simplify(f)
    prob=L(sp.Derivative(P.expr,(x,order),evaluate=False))
    steps.append(step("Simplificar el resultado","Combina los términos de la derivada.",L(ans)))
    known=not ans.has(sp.Derivative)
    return result(prob,"Reglas de derivación simbólica",steps,L(ans),"Derivada exacta calculada por las reglas de SymPy." if known else "Derivada que contiene una operación sin evaluar.","Se aplicaron las reglas de derivación; la expresión es válida sólo donde la función original y la derivada existen. "+dom_label(P,x),"exacto" if known else "no_resuelto")

def solve_limit(P,x,lo,direction,symbols):
    require(lo is not None,"Introduce el punto de aproximación, por ejemplo con el botón Límite.")
    a=simplify(parsed(lo,symbols).expr)
    require(not a.free_symbols and a.is_extended_real is True,"El punto debe ser real o infinito.")
    expr=simplify(P.expr)
    require_defined(P,x)
    D,known=domain(P,x)
    prob=L(sp.Limit(P.expr,x,a,dir=direction if a.is_finite else ("-" if a==sp.oo else "+")))
    steps=[]
    if a.is_finite:
        try:
            n,d=sp.fraction(sp.together(P.expr))
            na=simplify(n.subs(x,a));da=simplify(d.subs(x,a))
            steps.append(step("Sustitución inicial","Evalúa numerador y denominador para comprobar si aparece una indeterminación.",r"N("+L(a)+")="+L(na)+r",\quad D("+L(a)+")="+L(da)))
            if da==0 and na==0:
                t=sp.cancel(sp.together(P.expr))
                if t!=P.expr and verified_zero(t-P.expr):
                    steps.append(step("Factorizar y cancelar","La expresión simplificada es equivalente fuera de los puntos excluidos del dominio original.",L(P.expr)+"="+L(t)))
                else:
                    try:
                        se=sp.series(expr,x,a,4)
                        if not se.has(sp.zoo,sp.nan):
                            steps.append(step("Analizar términos dominantes","Una expansión local ayuda a identificar el comportamiento cerca del punto.",L(expr)+"="+L(se)))
                    except Exception: pass
            elif D.contains(a)==True and finite(expr.subs(x,a)):
                v=simplify(expr.subs(x,a))
                if a.is_finite and known:
                    # continuous_domain describes continuity, not merely definition.
                    steps.append(step("Aplicar continuidad","La expresión es continua en el punto; sustituye directamente.",L(v)))
        except Exception: pass
    else:
        steps.append(step("Analizar el infinito","Estudia el comportamiento asintótico en la dirección indicada."))
    dirs=[direction] if direction in ("+","-") or a.is_infinite else ["-","+"]
    vals=[]
    for side in dirs:
        # Check the real domain contains points arbitrarily close on this side.
        if known and a.is_finite:
            near=sp.Intersection(D,sp.Interval.open(a-1,a) if side=="-" else sp.Interval.open(a,a+1))
            if near==sp.S.EmptySet or (isinstance(near,sp.Interval) and (near.end!=a if side=="-" else near.start!=a)):
                vals.append(None);continue
        try: val=exact_limit(expr,x,a,side if side in ("+","-") else "+")
        except (ValueError,NotImplementedError): val=None
        vals.append(val)
        label="izquierda" if side=="-" else "derecha"
        steps.append(step("Calcular límite "+("al infinito" if a.is_infinite else "por la "+label),"Evalúa simbólicamente el comportamiento de la expresión.",L(sp.Limit(P.expr,x,a,dir=side if side in ("+","-") else ("-" if a==sp.oo else "+")))+"="+(L(val) if val is not None else r"\text{no determinado}")))
    if any(v is None or v.has(sp.Limit) or v in [sp.nan,sp.zoo] or isinstance(v,sp.AccumBounds) for v in vals):
        return result(prob,"Evaluación de límites",steps,r"\text{No determinado}","El límite no pudo determinarse o no existe en la dirección elegida.","No se afirma un valor numérico no comprobado.","no_resuelto")
    if len(vals)==2 and vals[0]!=vals[1] and not verified_zero(vals[0]-vals[1]):
        steps.append(step("Comparar límites laterales","Los límites por ambos lados son distintos; por lo tanto no existe el límite bilateral.",L(vals[0])+r"\ne "+L(vals[1])))
        return result(prob,"Comparación de límites laterales",steps,r"\text{No existe}","El límite bilateral no existe.","Los límites laterales calculados son diferentes.","verificado")
    v=vals[0]
    require(v.is_extended_real is not False,"El comportamiento en el dominio real no está definido.")
    steps.append(step("Concluir","Los límites laterales coinciden." if len(vals)==2 else "Se obtuvo el límite en la dirección solicitada.",L(v)))
    return result(prob,"Límites simbólicos",steps,L(v),"Límite "+("infinito." if v.is_infinite else "calculado simbólicamente."),"Se evaluaron las direcciones solicitadas. "+("Dominio real examinado." if known else "El dominio completo no se pudo determinar."),"verificado" if known else "condicionado")

def equality_problem(s,symbols):
    sides=split_top(s,"=")
    require(1<=len(sides)<=2 and all(sides),"Escribe una sola igualdad por ecuación.")
    A=parsed(sides[0],symbols);B=parsed(sides[1],symbols) if len(sides)==2 else Expression(sp.S.Zero,[])
    return A,B,Expression(sp.Add(A.expr,sp.Mul(-1,B.expr,evaluate=False),evaluate=False),A.restrictions+B.restrictions)

def verify_substitution(P, values):
    for typ,a in P.restrictions:
        v=simplify(a.subs(values))
        truth = v.is_zero is False if typ=="nz" else v.is_positive is True if typ=="gt" else v.is_nonnegative is True
        if not truth:
            if typ=="nz" and v.is_zero is True or typ=="gt" and v.is_nonpositive is True or typ=="ge" and v.is_negative is True:
                return False
            return None
    try:
        v=simplify(P.expr.subs(values))
        if v in (sp.nan,sp.zoo,sp.oo,-sp.oo) or v.is_real is False: return False
        return True if verified_zero(v) else False if v.is_zero is False else None
    except Exception: return None

def solve_equation(s,symbols,var):
    A,B,P=equality_problem(s,symbols)
    x=choose_var(P,symbols,var)
    f=simplify(P.expr)
    prob=L(A.expr)+"="+L(B.expr)
    D,known=domain(P,x)
    if D==sp.S.EmptySet:
        return result(prob,"Dominio real",[],r"\varnothing","No hay soluciones reales en el dominio.","El dominio está vacío.","verificado")
    steps=[step("Igualar a cero","Pasa los términos al primer miembro.",L(f)+"=0")]
    # Pedagogical procedure for polynomials.
    try:
        poly=sp.Poly(f,x)
        n=poly.degree()
        if n==1:
            a,b=poly.all_coeffs()
            steps.extend([step("Aislar la variable","Traslada el término independiente.",L(a*x)+"="+L(-b)),step("Despejar","Divide por el coeficiente de la incógnita; si contiene parámetros, exige que sea distinto de cero.",L(x)+"="+L(-b/a))])
        elif n==2:
            a,b,c=poly.all_coeffs();d=simplify(b*b-4*a*c)
            steps.extend([step("Identificar los coeficientes","Reconoce ax²+bx+c=0.",r"a="+L(a)+r",\quad b="+L(b)+r",\quad c="+L(c)),step("Calcular el discriminante","Usa Δ=b²−4ac.",r"\Delta="+L(d)),step("Aplicar la fórmula general","En los reales, se necesitan raíces del discriminante no negativas y a≠0.",L(x)+r"=\frac{-("+L(b)+r")\pm\sqrt{"+L(d)+r"}}{"+L(2*a)+"}")])
        elif n>2:
            fac=sp.factor(f)
            if fac!=f:steps.append(step("Factorizar el polinomio","Un producto es cero cuando al menos uno de sus factores es cero.",L(f)+"="+L(fac)))
            else:steps.append(step("Resolver el polinomio","Busca raíces exactas; si no existe una expresión elemental, puede usarse una representación simbólica de raíces."))
    except (sp.PolynomialError,AttributeError): 
        n,d=sp.fraction(sp.together(f))
        if d.has(x): steps.append(step("Eliminar el denominador","Resuelve el numerador manteniendo las restricciones del dominio.",L(n)+"=0"))
        else:steps.append(step("Aplicar el método simbólico","SymPy busca el conjunto de soluciones reales; no siempre existe un despeje elemental."))
    try: ans=sp.solveset(f,x,domain=sp.S.Reals)
    except NotImplementedError: ans=sp.ConditionSet(x,sp.Eq(f,0,evaluate=False),sp.S.Reals)
    if known: ans=sp.Intersection(ans,D)
    uncertain=False
    if isinstance(ans,sp.FiniteSet):
        good=[]
        for a in ans:
            verified=verify_substitution(P,{x:a})
            if verified is True:
                good.append(a)
                steps.append(step("Comprobar una raíz","Sustituye en la igualdad original y verifica el dominio.",L(x)+"="+L(a)+r"\quad\Longrightarrow\quad "+L(simplify(A.expr.subs(x,a)))+"="+L(simplify(B.expr.subs(x,a)))))
            elif verified is None:
                good.append(a);uncertain=True
                steps.append(step("Raíz condicionada","No se logró comprobar por completo la sustitución o las restricciones de esta raíz.",L(a)))
        ans=sp.FiniteSet(*good)
    if ans.has(sp.ConditionSet):
        return result(prob,"Ecuación simbólica",steps,L(ans),"No se aislaron todas las soluciones explícitas.","El conjunto condicionado conserva la ecuación original.","no_resuelto")
    steps.append(step("Conjunto solución","Conserva solamente valores del conjunto real y del dominio original.",L(ans)))
    checked=known and not uncertain
    return result(prob,"Resolución simbólica de ecuaciones reales",steps,L(ans),"Conjunto de soluciones reales." if checked else "Soluciones simbólicas condicionadas por el dominio.",("Se verificaron las raíces finitas por sustitución. " if isinstance(ans,sp.FiniteSet) and checked else "Se obtuvo el conjunto simbólico de soluciones. ")+dom_label(P,x),"verificado" if checked and isinstance(ans,sp.FiniteSet) else "exacto" if checked else "condicionado")

def rref_steps(M,cols,steps):
    M=sp.MutableDenseMatrix(M);r=0
    for c in range(cols):
        piv=next((i for i in range(r,M.rows) if M[i,c].is_zero is False),None)
        if piv is None: 
            if any(M[i,c].is_zero is None for i in range(r,M.rows)): raise MathProblem("La reducción de filas depende de parámetros no especificados.")
            continue
        if piv!=r:
            M.row_swap(r,piv);steps.append(step("Intercambiar filas","Coloca un pivote no nulo.",r"F_{"+str(r+1)+r"}\leftrightarrow F_{"+str(piv+1)+"}: "+L(M)))
        p=M[r,c]
        if p!=1:
            M.row_op(r,lambda a,j:simplify(a/p));steps.append(step("Normalizar pivote","Divide la fila por su pivote no nulo.",r"F_{"+str(r+1)+r"}\leftarrow F_{"+str(r+1)+r"}/("+L(p)+"): "+L(M)))
        for i in range(M.rows):
            if i==r:continue
            t=M[i,c]
            if t!=0:
                M.row_op(i,lambda a,j:simplify(a-t*M[r,j]))
                steps.append(step("Eliminar la columna","Resta un múltiplo de la fila del pivote.",r"F_{"+str(i+1)+r"}\leftarrow F_{"+str(i+1)+"}-("+L(t)+r")F_{"+str(r+1)+"}: "+L(M)))
        r+=1
        if r==M.rows: break
    return sp.ImmutableMatrix(M)

def solve_system(parts,symbols):
    require(2<=len(parts)<=4,"Se admiten sistemas de dos a cuatro ecuaciones.")
    eqs=[equality_problem(s,symbols) for s in parts]
    exprs=[simplify(P.expr) for A,B,P in eqs]
    vs=sorted(set().union(*[expr.free_symbols for expr in exprs]),key=lambda v:v.name)
    require(1<=len(vs)<=4,"El sistema admite hasta cuatro incógnitas.")
    prob=r"\begin{cases}"+r"\\".join(L(A.expr)+"="+L(B.expr) for A,B,P in eqs)+r"\end{cases}"
    steps=[step("Ordenar las incógnitas","Organiza las ecuaciones y conserva el orden de las variables.",r",\ ".join(L(v) for v in vs))]
    try:
        A,b=sp.linear_eq_to_matrix(exprs,vs)
        M=A.row_join(b)
        steps.append(step("Construir la matriz aumentada","Cada fila corresponde a una ecuación.",L(M)))
        R=rref_steps(M,len(vs),steps)
        steps.append(step("Leer la forma escalonada reducida","Los pivotes determinan las incógnitas y las columnas sin pivote pueden representar parámetros.",L(R)))
        ans=sp.linsolve((A,b),vs)
        meth="Eliminación de Gauss-Jordan"
    except sp.PolynomialError:
        ans=sp.nonlinsolve(exprs,vs);meth="Resolución simbólica de sistemas no lineales"
        steps.append(step("Resolver el sistema no lineal","SymPy obtiene los conjuntos candidatos mediante sus algoritmos simbólicos. No se dispone de una derivación manual universal."))
    except Exception as exc:
        # Linear algebra may raise NonlinearError (not a PolynomialError).
        if type(exc).__name__ not in ("NonlinearError","NonlinearTermError"): raise
        ans=sp.nonlinsolve(exprs,vs);meth="Resolución simbólica de sistemas no lineales"
        steps.append(step("Resolver el sistema no lineal","Se buscan las soluciones simultáneas de manera simbólica."))
    sols=[];param=False
    if isinstance(ans,sp.FiniteSet):
        for sol in ans:
            if not isinstance(sol,sp.Tuple) or len(sol)!=len(vs): param=True;sols.append(sol);continue
            if any(a.is_real is False for a in sol):continue
            vals=dict(zip(vs,sol));checks=[verify_substitution(P,vals) for _,_,P in eqs]
            if any(c is False for c in checks):continue
            if any(a.free_symbols or a.is_real is not True for a in sol) or not all(c is True for c in checks):param=True
            else:steps.append(step("Verificar la solución","Sustituye los valores en todas las ecuaciones y revisa sus restricciones.",r",\quad ".join(L(x)+"="+L(y) for x,y in vals.items())))
            sols.append(sol)
        ans=sp.FiniteSet(*sols)
    elif ans!=sp.S.EmptySet:param=True
    steps.append(step("Conjunto solución","Las tuplas siguen el orden de las incógnitas indicado al principio.",L(ans)))
    return result(prob,meth,steps,L(ans),"Soluciones reales del sistema." if not param else "Familias o soluciones condicionadas; revisa parámetros y dominio.","Las soluciones finitas explícitas se comprueban por sustitución en las ecuaciones originales. Las familias paramétricas no se certifican automáticamente.","verificado" if not param else "condicionado")

def solve_algebra(P,x,op):
    require_defined(P,x)
    e=P.expr
    D,known=domain(P,x)
    if op=="factorizar":
        ans=sp.factor(e);method="Factorización simbólica"
        steps=[step("Buscar factores comunes","Factoriza el polinomio o combina factores algebraicos dentro del dominio original.",L(ans))]
    elif op=="expandir":
        ans=sp.expand(e);method="Desarrollo algebraico"
        steps=[step("Distribuir productos y potencias","Aplica las propiedades distributivas para escribir la suma expandida.",L(ans))]
    else:
        ans=simplify(e);method="Simplificación algebraica exacta"
        steps=[step("Aplicar las operaciones","Usa aritmética racional exacta y combina términos semejantes.",L(ans))]
    if e.is_number:
        steps.insert(0,step("Respetar la jerarquía de operaciones","Evalúa paréntesis, potencias, productos, divisiones y sumas.",L(e)))
    checked=verified_zero(e-ans)
    steps.append(step("Conservar el dominio","Una simplificación o cancelación no elimina restricciones de la expresión original.",L(D) if known else ""))
    return result(L(e),method,steps,L(ans),"Expresión "+("factorizada." if op=="factorizar" else "expandida." if op=="expandir" else "simplificada."),("Se verificó la igualdad simbólica. " if checked else "No se pudo verificar completamente la igualdad. ")+dom_label(P,x),"verificado" if checked else "condicionado")

def solve_sum(P,x,lo,hi,symbols):
    require(lo is not None and hi is not None,"Utiliza la notación de sumatoria con índice y límites.")
    a=simplify(parsed(lo,symbols).expr);b=simplify(parsed(hi,symbols).expr)
    require(a.is_Integer and (b.is_Integer or b==sp.oo),"Los límites de sumatoria deben ser enteros; el superior puede ser infinito.")
    require(b==sp.oo or b>=a,"El límite superior debe ser igual o mayor al inferior.")
    f=simplify(P.expr)
    prob=L(sp.Sum(P.expr,(x,a,b)))
    steps=[]
    if b!=sp.oo and int(b-a)<=1000:
        vals=[]
        for i in range(int(a),int(b)+1):
            # Preserve restrictions; summands cannot be undefined even if simplified.
            for typ,r in P.restrictions:
                rr=simplify(r.subs(x,i))
                truth=rr.is_zero is False if typ=="nz" else rr.is_positive is True if typ=="gt" else rr.is_nonnegative is True
                require(truth,"Un sumando no está definido con certeza para el índice "+str(i)+".")
            v=f.subs(x,i)
            require(v.is_finite is True and v.is_real is not False,"Un sumando no es finito en el dominio real.")
            vals.append(v)
        total=simplify(sum(vals))
        steps.append(step("Contar los términos","Ambos extremos están incluidos.",r"N="+L(b-a+1)))
        steps.append(step("Evaluar los sumandos","Sustituye cada entero del intervalo y suma usando aritmética exacta.",("+".join(L(v) for v in vals) if len(vals)<=6 else "+".join(L(v) for v in vals[:3])+r"+\cdots+"+L(vals[-1]))+"="+L(total)))
        return result(prob,"Sumatoria finita",steps,L(total),"Suma finita exacta.","Se evaluaron y sumaron todos los índices; se conservaron las restricciones.","verificado")
    # A symbolic series requires checking its index domain before claiming convergence.
    D,known=domain(P,x)
    if not known or sp.Interval(a,b).is_subset(D) is not True:
        return result(prob,"Análisis del dominio",[step("Revisar los índices","No se pudo comprobar que todos los índices estén en el dominio, por lo que no se afirma convergencia.")],prob,"No se determinó la suma con seguridad.","Comprueba dominios y términos indefinidos.","no_resuelto")
    S=sp.Sum(f,(x,a,b))
    if b==sp.oo:
        try:c=S.is_convergent()
        except (NotImplementedError,ValueError):c=None
        if c==False:
            return result(prob,"Convergencia de series",[step("Examinar convergencia","El análisis simbólico determina que la serie diverge.")],r"\text{Divergente}","Serie divergente.","No se asigna una suma finita a una serie divergente.","exacto")
        if c!=True:
            return result(prob,"Convergencia de series",[],prob,"No se pudo certificar la convergencia.","No se afirma una suma infinita sin comprobar la convergencia.","no_resuelto")
        steps.append(step("Comprobar convergencia","El motor determina simbólicamente que la serie converge."))
    else:
        steps.append(step("Sumatoria de muchos términos","Usa la fórmula simbólica de suma sin enumerar cada término.",r"N="+L(b-a+1)))
    ans=S.doit()
    if ans.has(sp.Sum) or not finite(ans):
        return result(prob,"Sumatoria simbólica",steps,L(ans),"No se obtuvo una suma explícita.","No se dispone de un resultado finito comprobado.","no_resuelto")
    steps.append(step("Evaluar la suma","SymPy obtiene el resultado utilizando sus reglas de sumación.",L(ans)))
    return result(prob,"Sumación simbólica",steps,L(ans),"Resultado exacto de la sumatoria.","El dominio se comprobó; para series infinitas se verificó la convergencia simbólicamente.","exacto")

def solve_taylor(s,symbols):
    m=re.fullmatch(r"taylor\s*\((.*)\)",s,re.I|re.S)
    require(m,"Escribe taylor(función, variable, centro, grado).")
    p=split_top(m[1])
    require(len(p)==4 and p[1] in VAR,"Escribe taylor(función, variable, centro, grado).")
    P=parsed(p[0],symbols);x=choose_var(P,symbols,p[1]);a=simplify(parsed(p[2],symbols).expr);n=simplify(parsed(p[3],symbols).expr)
    require(n.is_Integer and 0<=n<=10 and a.is_real is True and not a.free_symbols,"El grado está entre 0 y 10 y el centro debe ser un número real.")
    require_defined(P,x)
    D,known=domain(P,x);require(known and D.contains(a)==True,"No se pudo comprobar que el centro esté en el dominio.")
    f=simplify(P.expr)
    ser=sp.series(f,x,a,int(n)+1)
    require(not ser.has(sp.zoo,sp.nan,sp.oo) and not ser.removeO().has(sp.log(x-a)), "No se obtuvo una serie de Taylor ordinaria en ese punto.")
    steps=[step("Fórmula de Taylor","La serie usa las derivadas evaluadas en el centro.",r"\sum_{k=0}^{"+str(n)+r"}\frac{f^{(k)}(a)}{k!}(x-a)^k")]
    total=sp.S.Zero
    for k in range(int(n)+1):
        dk=sp.diff(f,x,k);v=simplify(dk.subs(x,a));require(finite(v) and v.is_real is not False,"Alguna derivada no es finita en el centro.")
        term=v/sp.factorial(k)*(x-a)**k; total+=term
        steps.append(step("Término de orden "+str(k),"Evalúa la derivada y divide por el factorial del orden.",r"\frac{"+L(v)+"}{"+L(sp.factorial(k))+"}"+L((x-a)**k)+"="+L(term)))
    require(verified_zero(total-ser.removeO()),"La expresión no admite una serie de Taylor ordinaria de este orden.")
    return result(L(f),"Polinomio de Taylor",steps,L(ser),"Desarrollo de Taylor hasta orden "+str(n)+".","Se comparó el polinomio de derivadas con la expansión simbólica.","verificado")

def solve_matrix(s,symbols):
    m=re.fullmatch(r"(det|inv|rref)\s*\((.*)\)",s,re.I|re.S)
    require(m,"Usa det([[1,2],[3,4]]), inv(...) o rref(...).")
    op=m[1].lower();raw=m[2].strip()
    require(raw.startswith("[") and raw.endswith("]"),"Escribe las filas entre corchetes.")
    rows=[]
    for row in split_top(raw[1:-1]):
        require(row.startswith("[") and row.endswith("]"),"Cada fila debe estar entre corchetes.")
        vals=[simplify(parsed(v,symbols).expr) for v in split_top(row[1:-1])]
        require(1<=len(vals)<=5 and all(v.is_number and v.is_finite is True and v.is_real is True for v in vals),"Se admiten matrices numéricas reales de hasta 5×5.")
        rows.append(vals)
    require(1<=len(rows)<=5 and all(len(r)==len(rows[0]) for r in rows),"Todas las filas deben tener igual longitud.")
    M=sp.Matrix(rows);steps=[step("Construir la matriz","Conserva el orden de filas y columnas.",L(M))]
    if op=="det":
        require(M.rows==M.cols,"El determinante requiere una matriz cuadrada.")
        ans=M.det()
        if M.rows==2:steps.append(step("Determinante 2×2","Multiplica la diagonal principal y resta el producto de la secundaria.",L(M[0,0]*M[1,1])+"-"+L(M[0,1]*M[1,0])+"="+L(ans)))
        else:steps.append(step("Expansión por cofactores","Expande respecto de la primera fila.",L(sum(M[0,j]*M.cofactor(0,j) for j in range(M.cols)))+"="+L(ans)))
        return result(r"\det"+L(M),"Determinante exacto",steps,L(ans),"Determinante calculado simbólicamente.","Se aplicó la identidad de determinantes.","exacto")
    if op=="inv":
        require(M.rows==M.cols and M.det()!=0,"La inversa requiere una matriz cuadrada de determinante no nulo.")
        augmented=M.row_join(sp.eye(M.rows));steps.append(step("Adjuntar la identidad","Forma [A|I] para aplicar Gauss-Jordan.",L(augmented)))
        R=rref_steps(augmented,M.cols,steps);ans=R[:,M.cols:]
        checked=M*ans==sp.eye(M.rows)
        return result(L(M)+r"^{-1}","Inversión por Gauss-Jordan",steps,L(ans),"Matriz inversa.","Se comprobó el producto A·A⁻¹=I." if checked else "No se certificó el producto identidad.","verificado" if checked else "condicionado")
    ans=rref_steps(M,M.cols,steps)
    return result(L(M),"Gauss-Jordan",steps,L(ans),"Forma escalonada reducida.","Se aplicaron operaciones elementales de fila.","exacto")

def solve(problem,mode="auto"):
    """Entrada pública segura. El resultado es JSON con pasos, no código."""
    try:
        require(isinstance(problem,str) and 0<len(problem.strip())<=MAX_INPUT,"Escribe un problema de hasta "+str(MAX_INPUT)+" caracteres.")
        require(mode in ("auto","integral","derivada","limite","ecuacion","simplificar","factorizar","expandir","serie","taylor","matriz"),"Operación no admitida.")
        symbols={}
        op,s,var,lo,hi,direction,order=notation(problem,mode)
        if op=="taylor": return {"ok":True,"result":solve_taylor(s,symbols)}
        if op=="matriz": return {"ok":True,"result":solve_matrix(s,symbols)}
        if op=="ecuacion":
            p=split_top(s,";\n")
            p=[a for a in p if a]
            return {"ok":True,"result":solve_system(p,symbols) if len(p)>1 else solve_equation(s,symbols,var)}
        P=parsed(s,symbols)
        x=choose_var(P,symbols,var)
        if op=="integral":R=solve_integral(P,x,lo,hi,symbols)
        elif op=="derivada":R=solve_derivative(P,x,order)
        elif op=="limite":R=solve_limit(P,x,lo,direction,symbols)
        elif op=="serie":R=solve_sum(P,x,lo,hi,symbols)
        elif op in ("simplificar","factorizar","expandir"):R=solve_algebra(P,x,op)
        else:raise MathProblem("La operación está fuera del catálogo local.")
        return {"ok":True,"result":R}
    except MathProblem as e:
        return {"ok":False,"reason":str(e)}
    except (NotImplementedError,ValueError,TypeError,ZeroDivisionError,OverflowError,RecursionError,sp.PolynomialError):
        return {"ok":False,"reason":"No se pudo determinar un procedimiento seguro para esta expresión. Revisa su notación, el dominio y los parámetros."}
    except Exception as e:
        # No se filtra código interno ni se finge una solución matemática.
        return {"ok":False,"reason":"El motor simbólico no pudo completar este problema ("+type(e).__name__+")."}

def solve_json(problem,mode):
    return json.dumps(solve(problem,mode),ensure_ascii=False)
