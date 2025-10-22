import numpy as np
from scipy.integrate import solve_ivp
import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc
import plotly.graph_objects as go

# -------------------- Core math --------------------
TAU = 2 * np.pi

def grid_field(f, xlim=(-4, 4), ylim=(-4, 4), n=20):
    xs = np.linspace(xlim[0], xlim[1], n)
    ys = np.linspace(ylim[0], ylim[1], n)
    X, Y = np.meshgrid(xs, ys)
    U, V = f(X, Y)
    s = np.hypot(U, V) + 1e-9
    return X, Y, U/s, V/s, s

def integrate_trajectories(f, seeds, t_span=(0, 40), dt=0.02):
    curves = []
    for x0, y0 in seeds:
        def rhs(t, z):
            u, v = f(z[0], z[1])
            return [u, v]
        try:
            sol = solve_ivp(rhs, t_span, [x0, y0], max_step=dt, rtol=1e-6, atol=1e-8)
            curves.append((sol.y[0], sol.y[1]))
        except Exception:
            continue
    return curves

def linear_system(a, b, c, d):
    def f(X, Y):
        return a * X + b * Y, c * X + d * Y
    return f

def linear_classification(a, b, c, d):
    tr = a + d
    det = a * d - b * c
    disc = tr**2 - 4 * det
    if det < 0:
        k = "Сідло"
    else:
        if disc < 0:
            if abs(tr) < 1e-8:
                k = "Центр"
            elif tr < 0:
                k = "Стійкий фокус"
            else:
                k = "Нестійкий фокус"
        elif disc > 0:
            if tr < 0:
                k = "Стійкий вузол"
            elif tr > 0:
                k = "Нестійкий вузол"
            else:
                k = "Вироджений випадок"
        else:
            k = "Вироджений вузол/центр"
    return k, tr, det, disc

def Z_linear(phi, a, b, c, d):
    s, cph = np.sin(phi), np.cos(phi)
    return d * s**2 + (b + c) * s * cph + a * cph**2

def N_linear(phi, a, b, c, d):
    s, cph = np.sin(phi), np.cos(phi)
    return -b * s**2 + (d - a) * s * cph + c * cph**2

def integral_Z_over_N(a, b, c, d, n=4000):
    ph = np.linspace(0, TAU, n, endpoint=False)
    Z = Z_linear(ph, a, b, c, d)
    N = N_linear(ph, a, b, c, d)
    m = np.abs(N) > 1e-6
    return float(np.trapz(Z[m]/N[m], ph[m]))

def homog_polar(A, B, m=2):
    def f(X, Y):
        r = np.hypot(X, Y) + 1e-9
        phi = np.arctan2(Y, X)
        rdot = (r**m) * A(phi)
        phidot = (r**(m-1)) * B(phi)
        U = rdot * np.cos(phi) - r * np.sin(phi) * phidot
        V = rdot * np.sin(phi) + r * np.cos(phi) * phidot
        return U, V
    return f

def ex_center_linear():        return linear_system(0.0, -1.0, 1.0, 0.0)
def ex_stable_focus():         return linear_system(-0.6, -1.0, 1.0, -0.6)
def ex_unstable_focus():       return linear_system(0.6, -1.0, 1.0, 0.6)
def ex_quadratic_rays():
    def f(X, Y): return X*X - Y*Y, 2*X*Y
    return f
def ex_cubic_three_rays():
    def f(X, Y): return X**3 - 3*X*Y**2, 3*X**2*Y - Y**3
    return f
def ex_polar_center_m2():      return homog_polar(lambda p: 0.25*np.sin(2*p), lambda p: 1+0*p, m=2)
def ex_polar_stable_focus_m3():return homog_polar(lambda p: -0.2+0*p,      lambda p: 1+0*p, m=3)
def ex_polar_unstable_focus_m3():return homog_polar(lambda p: 0.2+0*p,     lambda p: 1+0*p, m=3)
def ex_quasi_saddle_spiral():
    k = 0.15
    def f(X, Y):
        P = X**2 - Y**2 - k*X*Y - 0.1*Y
        Q = 2*X*Y + k*(X**2+Y**2) + 0.1*X
        return P, Q
    return f
def ex_swirl_quartic():
    def f(X, Y):
        r2 = X**2 + Y**2
        return -(X*r2) + Y, -(Y*r2) - X
    return f

PRESETS = {
    "Лінійна: центр": ex_center_linear,
    "Лінійна: стійкий фокус": ex_stable_focus,
    "Лінійна: нестійкий фокус": ex_unstable_focus,
    "Однорідна m=2: промені": ex_quadratic_rays,
    "Однорідна m=3: три промені": ex_cubic_three_rays,
    "Полярна m=2: центр": ex_polar_center_m2,
    "Полярна m=3: стійкий фокус": ex_polar_stable_focus_m3,
    "Полярна m=3: нестійкий фокус": ex_polar_unstable_focus_m3,
    "Квазі-однорідна: сідло-спіраль": ex_quasi_saddle_spiral,
    "Нелінійний вихор m=4": ex_swirl_quartic,
}

# -------------------- Plotting (simple) --------------------
def figure_phase_portrait(f, xlim=(-4, 4), ylim=(-4, 4), title="", template="plotly_white"):
    X, Y, U, V, _ = grid_field(f, xlim=xlim, ylim=ylim, n=20)
    fig = go.Figure()
    fig.add_trace(go.Cone(
        x=X.flatten(), y=Y.flatten(), z=0*X.flatten(),
        u=U.flatten(), v=V.flatten(), w=0*U.flatten(),
        sizemode="absolute", sizeref=0.6, showscale=False,
        anchor="tip", name="field", opacity=0.9
    ))

    seeds = []
    for r in np.linspace(0.8, 3.2, 7):
        for ang in np.linspace(0, TAU, 12, endpoint=False):
            seeds.append((r*np.cos(ang), r*np.sin(ang)))

    curves = integrate_trajectories(lambda x, y: f(np.array([x]), np.array([y])),
                                    seeds, t_span=(0, 60), dt=0.03)
    for x, y in curves:
        fig.add_trace(go.Scattergl(x=x, y=y, mode="lines",
                                   line=dict(width=2),
                                   hoverinfo="none", showlegend=False))

    fig.update_layout(
        title=title, height=520,
        margin=dict(l=20, r=20, t=50, b=20),
        xaxis=dict(scaleanchor="y", scaleratio=1, range=[xlim[0], xlim[1]], zeroline=True),
        yaxis=dict(range=[ylim[0], ylim[1]], zeroline=True),
        template=template,
        paper_bgcolor="white",
        plot_bgcolor="white",
    )
    return fig

def eigen_overlay(a, b, c, d, R=3.8):
    M = np.array([[a, b], [c, d]])
    w, V = np.linalg.eig(M)
    lines = []
    for i in range(2):
        v = np.real(V[:, i])
        v = v/np.linalg.norm(v)
        x = np.array([-R, R])*v[0]
        y = np.array([-R, R])*v[1]
        lines.append(go.Scatter(x=x, y=y, mode="lines",
                                line=dict(width=2, dash="dot"),
                                showlegend=False))
    return lines, w

# -------------------- App (single page) --------------------
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = "Односторінковий інтерфейс — однорідні та квазіоднорідні системи"

# Блок 1: Лінійна система
linear_controls = dbc.Card(
    [
        html.H5("Лінійна система:  x' = ax + by,  y' = cx + dy", className="mb-3"),
        dbc.Row([
            dbc.Col([html.Small("a"), dcc.Slider(-2, 2, 0.01, value=-0.2, id="a")], md=6),
            dbc.Col([html.Small("b"), dcc.Slider(-2, 2, 0.01, value=-1.0, id="b")], md=6),
        ], className="g-2"),
        dbc.Row([
            dbc.Col([html.Small("c"), dcc.Slider(-2, 2, 0.01, value=1.0, id="c")], md=6),
            dbc.Col([html.Small("d"), dcc.Slider(-2, 2, 0.01, value=-0.2, id="d")], md=6),
        ], className="g-2"),
        dbc.Button("Оновити", id="btn-update-lin", color="primary", className="mt-3 w-100"),
        html.Div(id="lin-info", className="mt-3"),
    ],
    body=True
)

# Блок 2: Приклади
preset_controls = dbc.Card(
    [
        html.H5("Приклади"),
        dcc.Dropdown(
            options=[{"label": k, "value": k} for k in PRESETS.keys()],
            value="Лінійна: центр",
            id="preset",
            clearable=False
        ),
        dbc.Button("Побудувати", id="btn-build-preset", color="primary", className="mt-3 w-100"),
        dbc.Checkbox(id="dark", value=False, label="Темний режим графіка", className="mt-2"),
    ],
    body=True
)

# Блок 3: Демонстрація (r(t), φ(t))
demo_controls = dbc.Card(
    [
        html.H5("Демонстрація"),
        dcc.Dropdown(
            options=[{"label": k, "value": k} for k in PRESETS.keys()],
            value="Полярна m=2: центр",
            id="demo-preset",
            clearable=False
        ),
        dbc.Button("Показати", id="btn-build-demo", className="mt-3 w-100", color="primary"),
    ],
    body=True
)

app.layout = dbc.Container(
    [
        # Заголовок страницы
        dbc.Row(
            [
                dbc.Col(html.H3("Однорідні та квазіоднорідні рівняння на площині"), md=12),

            ],
            className="mt-4 mb-2"
        ),

        # Секция 1: Лінійна система
        dbc.Row(
            [
                dbc.Col(linear_controls, md=4),
                dbc.Col(dcc.Loading(dcc.Graph(id="fig-linear"), type="circle"), md=8),
            ],
            className="gy-4 mt-1"
        ),
        html.Hr(),

        # Секция 2: Приклади
        dbc.Row(
            [
                dbc.Col(preset_controls, md=4),
                dbc.Col(dcc.Loading(dcc.Graph(id="fig-preset"), type="circle"), md=8),
            ],
            className="gy-4"
        ),
        html.Hr(),

        # Секция 3: Демонстрація
        dbc.Row(
            [
                dbc.Col(demo_controls, md=4),
                dbc.Col(dcc.Loading(dcc.Graph(id="fig-demo"), type="circle"), md=8),
            ],
            className="gy-4"
        ),
        dbc.Row(
            [
                dbc.Col(dcc.Loading(dcc.Graph(id="fig-rt"), type="circle"), md=6),
                dbc.Col(dcc.Loading(dcc.Graph(id="fig-phit"), type="circle"), md=6),
            ],
            className="gy-4"
        ),

        html.Br()
    ],
    fluid=True
)

# -------------------- Callbacks --------------------
@app.callback(
    Output("fig-linear", "figure"),
    Output("lin-info", "children"),
    Input("btn-update-lin", "n_clicks"),
    State("a", "value"), State("b", "value"), State("c", "value"), State("d", "value"),
    prevent_initial_call=False
)
def update_linear(_, a, b, c, d):
    f = linear_system(a, b, c, d)
    fig = figure_phase_portrait(lambda X, Y: f(X, Y), title="Лінійна система", template="plotly_white")
    kind, tr, det, disc = linear_classification(a, b, c, d)
    I = integral_Z_over_N(a, b, c, d)
    lines, _ = eigen_overlay(a, b, c, d)
    for L in lines:
        fig.add_trace(L)

    pills = dbc.Stack(
        [
            dbc.Badge(f"{kind}", color="primary", pill=True),
            dbc.Badge(f"tr={tr:.3f}", color="secondary", pill=True),
            dbc.Badge(f"det={det:.3f}", color="secondary", pill=True),
            dbc.Badge(f"Δ={disc:.3f}", color="secondary", pill=True),
            dbc.Badge(f"∫Z/N≈{I:.4f}", color="warning", pill=True),
        ],
        direction="horizontal", gap=2
    )
    return fig, pills

@app.callback(
    Output("fig-preset", "figure"),
    Input("btn-build-preset", "n_clicks"),
    State("preset", "value"),
    State("dark", "value"),
    prevent_initial_call=False
)
def build_preset(_, name, dark):
    f = PRESETS[name]()
    t = "plotly_dark" if dark else "plotly_white"
    return figure_phase_portrait(lambda X, Y: f(X, Y), title=f"Приклад: {name}", template=t)

@app.callback(
    Output("fig-demo", "figure"),
    Output("fig-rt", "figure"),
    Output("fig-phit", "figure"),
    Input("btn-build-demo", "n_clicks"),
    State("demo-preset", "value"),
    prevent_initial_call=False
)
def build_demo(_, name):
    f = PRESETS[name]()
    fig = figure_phase_portrait(lambda X, Y: f(X, Y), title=f"Демонстрація: {name}", template="plotly_white")

    def rhs(t, z):
        u, v = f(z[0], z[1])
        return [u, v]
    sol = solve_ivp(rhs, (0, 60), [2.5, 0.8], max_step=0.02)
    x, y, t = sol.y[0], sol.y[1], sol.t
    r = np.hypot(x, y)
    phi = np.unwrap(np.arctan2(y, x))

    fr = go.Figure(go.Scatter(x=t, y=r, mode="lines"))
    fr.update_layout(title="r(t)", template="plotly_white", height=300, margin=dict(l=20, r=20, t=40, b=20))

    fphi = go.Figure(go.Scatter(x=t, y=phi, mode="lines"))
    fphi.update_layout(title="φ(t)", template="plotly_white", height=300, margin=dict(l=20, r=20, t=40, b=20))

    return fig, fr, fphi

if __name__ == "__main__":
    app.run(debug=False)
