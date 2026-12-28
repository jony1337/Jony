import numpy as np

from trader import kitores as k


def z(seed=0, days=500, drift=0.0, trend=0.0, per=1, m=60):
    """Véletlen részvény szerveridőben; `trend`: a nap első gyertyájának iránya folytatódik."""
    rng = np.random.default_rng(seed)
    d0 = int(np.datetime64("2023-01-02", "D").astype(int))
    dd = [d for d in range(d0, d0 + days * 2) if (d + 3) % 7 < 5][:days]
    t = np.array([d * 86400 + 34200 + 7 * 3600 + 300 // per * j for d in dd for j in range(78 * per)])
    r = rng.normal(drift, 0.002 / m ** 0.5, (days, 78, m))
    r[:, 1:] += trend * np.sign(r[:, :1].sum(2, keepdims=True)) * 0.002 / m
    c = 100 * np.exp(np.cumsum(r.ravel()))
    p = np.column_stack([np.r_[100, c[:-1]].reshape(-1, m // per)[:, :1], c.reshape(-1, m // per)])
    return {"t": t, "o": p[:, 0], "h": p.max(1), "l": p.min(1), "c": p[:, -1], "v": rng.lognormal(10, 0.5, len(p))}


def test_veletlen_aron_nincs_nyereseg_a_rossz_es_a_jo_valtozat_kozrefogja_a_nullat():
    st = {str(i): k.orb(k.grid(z(i))) for i in range(12)}
    b, g = k.portfolio(st, "bad", 0)[1], k.portfolio(st, "good", 0)[1]
    assert b.mean() / b.std() * len(b) ** 0.5 < 2 and b.mean() <= g.mean()
    d, r, n = k.band(k.grid(z(5, 900)), 0)
    assert n > 100 and abs(r.mean() / r.std() * len(r) ** 0.5) < 2.5


def test_valodi_folytatast_megtalalja():
    st = {str(i): k.orb(k.grid(z(i, trend=0.3))) for i in range(12)}
    r = k.portfolio(st, "bad", 5)[1]
    assert r.mean() / r.std() * len(r) ** 0.5 > 3


def test_nem_lat_elore():
    a = z(1, 100)
    cut = {x: y[:78 * 60] for x, y in a.items()}
    f, p = k.orb(k.grid(a)), k.orb(k.grid(cut))
    for key in ("rel", "bad", "good"):
        np.testing.assert_allclose(f[key][:60], p[key])
    np.testing.assert_allclose(k.band(k.grid(a), 1)[1][:len(k.band(k.grid(cut), 1)[1])], k.band(k.grid(cut), 1)[1])


def test_egy_perces_gyertyan_a_ket_valtozat_kozel_van_es_nulla_koruli():
    x = [k.orb(k.grid(z(i, 300, per=5, m=600), 60)) for i in range(12)]
    bad, good = (np.nanmean(np.concatenate([q[v] for q in x])) * 1e4 for v in ("bad", "good"))

    assert bad <= good and good - bad < 12 and bad < 4 and good > -4      # a mintavételi hiba kb. 1,5 bp


def test_oraatallitas_hete():
    a = z(2, 60)
    late = {**a, "t": a["t"] - np.where(a["t"] // 86400 >= a["t"][-1] // 86400 - 10, 3600, 0)}
    np.testing.assert_allclose(k.grid(late)["c"], k.grid(a)["c"])
