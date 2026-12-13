"""Bot BTC por rangos en modo real (24/10/2026; lotes desde el 02/11) contra un BingX spot falso.

El exchange falso responde con la forma real de BingX spot (ids numéricos, cantidades como
texto, fee negativo y en BTC en la compra, en USDT en la venta) y llena las órdenes límite de
venta cuando el máximo de la vela llega al precio, que es la regla del backtest.
"""
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import requests

import pkg.btc_rangos as papel
import pkg.btc_rangos_real as br
from pkg import btc_rangos_lotes as ml
from pkg import btc_rangos_motor as mm
from pkg.bingx_spot import ClienteSpot

CFG = json.loads(br.CONFIG_PATH.read_text(encoding="utf-8"))
STEP = 1e-6
PROD = Path(__file__).parent / "datos" / "btc_rangos_v04_20261102"
# el 22/02 hay un atrapado (desde el 19/02): 80 USDT lo reemplazan; 30 y 100 van en tercios
DEPOSITOS = {pd.Timestamp("2024-02-22 07:00"): [(80.0, 1)], pd.Timestamp("2024-02-26 10:00"): [(30.0, 2)],
             pd.Timestamp("2024-03-08 09:00"): [(100.0, 3)]}


def serie(dias=75, semilla=7):
    idx = pd.date_range("2024-01-01", periods=dias * 24, freq="h")
    rng = np.random.default_rng(semilla)
    c = 40_000 * np.exp(np.cumsum(rng.normal(0, 0.006, len(idx))))
    o = np.r_[c[0], c[:-1]]
    hi = np.maximum(o, c) * (1 + rng.uniform(0, 0.004, len(idx)))
    lo = np.minimum(o, c) * (1 - rng.uniform(0, 0.004, len(idx)))
    return pd.DataFrame({"open": o, "high": hi, "low": lo, "close": c}, index=idx)


def red_retiro_bingx(comision_btc: str = "0.00005"):
    """La respuesta de `capital/config/getall?coin=BTC` de BingX del 01/12/2026."""
    return [{"coin": "BTC", "name": "BTC", "networkList": [
        {"name": "BTC", "network": "BTC", "isDefault": True, "minConfirm": 2, "withdrawEnable": True,
         "depositEnable": True, "withdrawFee": comision_btc, "withdrawMax": "82.28881398", "withdrawMin": "0.000056",
         "depositMin": "0.00009", "withdrawPrecision": 8, "depositPrecision": 8, "contractAddress": "",
         "needTagOrMemo": "false", "displayName": "BTC"},
        {"name": "BTC", "network": "BEP20", "isDefault": True, "minConfirm": 10, "withdrawEnable": True,
         "depositEnable": True, "withdrawFee": "0.000001", "withdrawMax": "82.28881398", "withdrawMin": "0.000083",
         "depositMin": "0.000012", "withdrawPrecision": 8, "depositPrecision": 18,
         "contractAddress": "0x7130d2a12b9bcbfae4f2634d864a1ee1ce3ead9c", "needTagOrMemo": "false",
         "displayName": "BTCBEP20"}]}]


class BingxSpotFalso:
    def __init__(self, usdt=186.66, slippage=0.0005, fee=0.001):  # el saldo spot real al 24/10
        self.usdt, self.usdt_lock, self.btc, self.btc_lock = usdt, 0.0, 0.0, 0.0
        self.precio = 40_000.0
        self.slip, self.fee = slippage, fee
        self.ordenes = {}
        self.sig_id = 1_850_000_000_000_000_000
        self.rechazar = None      # code a devolver en la próxima orden
        self.timeout_tras_crear = False
        self.llenado_parcial = None  # fracción a llenar en la próxima vela
        self.no_existe_tras_cancelar = 0  # queries que contestan 100404 justo después de cancelar
        self._sin_ver = 0
        self.comision_retiro = "0.00005"  # BTC por la red BTC, como contestó BingX el 01/12/2026
        self.redes_retiro_caidas = False
        self.consultas_retiro = 0

    # --- simulación del mercado ---
    def jugar_vela(self, high: float) -> None:
        for o in self.ordenes.values():
            if o["side"] == "SELL" and o["status"] in ("NEW", "PARTIALLY_FILLED") and high >= o["price"]:
                frac = self.llenado_parcial or 1.0
                self.llenado_parcial = None
                self._llenar_venta(o, o["price"], o["origQty"] * frac - o["executedQty"])

    def _llenar_venta(self, o, precio, qty):
        qty = round(qty, 6)
        quote = qty * precio
        fee = quote * self.fee
        o["executedQty"] += qty
        o["cummulativeQuoteQty"] += quote
        o["fee"] += fee
        o["feeAsset"] = "USDT"
        self.btc_lock -= qty
        self.usdt += quote - fee
        o["status"] = "FILLED" if o["executedQty"] >= o["origQty"] - 1e-12 else "PARTIALLY_FILLED"

    # --- API ---
    def __call__(self, metodo, path, params, firmado):
        ok = lambda data: {"code": 0, "msg": "", "data": data}
        if path.endswith("common/symbols"):
            return ok({"symbols": [{"symbol": "BTC-USDT", "minQty": 0.0001826, "maxQty": 18.2, "minNotional": 0.5,
                                    "tickSize": 0.01, "stepSize": 1e-06, "apiStateSell": True, "apiStateBuy": True}]})
        if path.endswith("account/balance"):
            return ok({"balances": [{"asset": "USDT", "free": f"{self.usdt:.8f}", "locked": f"{self.usdt_lock:.8f}"},
                                    {"asset": "BTC", "free": f"{self.btc:.8f}", "locked": f"{self.btc_lock:.8f}"}]})
        if path.endswith("ticker/price"):
            return ok([{"symbol": "BTC_USDT", "trades": [{"price": f"{self.precio:.2f}", "volume": "0.01"}]}])
        if path.endswith("ticker/bookTicker"):
            return ok([{"symbol": "BTC-USDT", "bidPrice": f"{self.precio:.2f}", "askPrice": f"{self.precio + 0.01:.2f}"}])
        if path.endswith("user/commissionRate"):
            return ok({"takerCommissionRate": self.fee, "makerCommissionRate": self.fee})
        if path.endswith("capital/config/getall"):
            self.consultas_retiro += 1
            if self.redes_retiro_caidas:
                return {"code": 100500, "msg": "internal error", "data": None}
            return ok(red_retiro_bingx(self.comision_retiro))
        if path.endswith("trade/order"):
            if self.rechazar:
                code, self.rechazar = self.rechazar, None
                return {"code": code, "msg": "order rejected", "data": {}}
            oid = self.sig_id
            self.sig_id += 7
            o = {"orderId": oid, "clientOrderID": params["newClientOrderId"], "side": params["side"],
                 "type": params["type"], "price": float(params.get("price", 0)), "origQty": 0.0,
                 "executedQty": 0.0, "cummulativeQuoteQty": 0.0, "fee": 0.0, "feeAsset": "", "status": "NEW"}
            if params["type"] == "MARKET":
                usdt = float(params["quoteOrderQty"])
                assert usdt <= self.usdt + 1e-9, "compra sin saldo"
                fill = self.precio * (1 + self.slip)
                qty = math.floor(usdt / fill / STEP + 1e-9) * STEP
                o.update(origQty=qty, executedQty=qty, cummulativeQuoteQty=qty * fill, fee=qty * self.fee,
                         feeAsset="BTC", status="FILLED")
                self.usdt -= qty * fill
                self.btc += qty * (1 - self.fee)
            else:
                qty = float(params["quantity"])
                assert abs(qty / STEP - round(qty / STEP)) < 1e-6, "cantidad fuera del step"
                assert abs(o["price"] / 0.01 - round(o["price"] / 0.01)) < 1e-6, "precio fuera del tick"
                assert qty <= self.btc + 1e-12, "venta sin BTC"
                o["origQty"] = qty
                self.btc -= qty
                self.btc_lock += qty
                if o["price"] <= self.precio:  # límite bajo el mercado: se llena ya, al mercado
                    self._llenar_venta(o, self.precio, qty)
            self.ordenes[oid] = o
            if self.timeout_tras_crear:
                self.timeout_tras_crear = False
                raise requests.exceptions.ReadTimeout("timeout")
            return ok(self._json(o))
        if path.endswith("trade/query"):
            if "orderId" in params:
                o = self.ordenes.get(int(params["orderId"]))
            else:
                o = next((x for x in self.ordenes.values() if x["clientOrderID"] == params["clientOrderID"]), None)
            if o is None or self._sin_ver:
                self._sin_ver = max(self._sin_ver - 1, 0)
                return {"code": 100404, "msg": "order not exist", "data": {}}
            return ok(self._json(o))
        if path.endswith("trade/cancel"):
            o = self.ordenes[int(params["orderId"])]
            if o["status"] in ("NEW", "PARTIALLY_FILLED"):
                resto = o["origQty"] - o["executedQty"]
                self.btc_lock -= resto
                self.btc += resto
                o["status"] = "CANCELED"
            self._sin_ver = self.no_existe_tras_cancelar
            return ok(self._json(o))
        raise AssertionError(f"endpoint no previsto {path}")

    @staticmethod
    def _json(o):
        return {"symbol": "BTC-USDT", "orderId": o["orderId"], "clientOrderID": o["clientOrderID"],
                "price": f"{o['price']:.2f}", "origQty": f"{o['origQty']:.6f}",
                "executedQty": f"{o['executedQty']:.6f}", "cummulativeQuoteQty": f"{o['cummulativeQuoteQty']:.8f}",
                "status": o["status"], "type": o["type"], "side": o["side"], "fee": f"{-o['fee']:.10f}",
                "feeAsset": o["feeAsset"], "time": 1, "updateTime": 1, "origQuoteOrderQty": "0"}


@pytest.fixture
def entorno(tmp_path, monkeypatch):
    cfg = dict(CFG, enabled=True, modo="real")
    f = tmp_path / "btc_rangos_real.json"
    f.write_text(json.dumps(cfg), encoding="utf-8")
    monkeypatch.setattr(br, "CONFIG_PATH", f)
    monkeypatch.setattr(br, "OUT_DIR", tmp_path / "real")
    monkeypatch.setattr(br, "_AVISADO", set())
    monkeypatch.setattr(br, "_ERRORES", {"seguidos": 0})
    monkeypatch.setattr("pkg.bingx_spot.time.sleep", lambda s: None)
    avisos = []
    monkeypatch.setattr(br, "_emitir", lambda cat, sev, **kw: avisos.append((cat, sev, kw)))
    ex = BingxSpotFalso()
    return {"cfg": cfg, "cfg_path": f, "avisos": avisos, "dir": tmp_path / "real", "ex": ex,
            "cli": ClienteSpot(transporte=ex)}


class Reloj:
    """Corre el job hora a hora: antes de cada corrida el exchange 'juega' la vela que cerró."""

    def __init__(self, entorno, full, k):
        self.e, self.full, self.k = entorno, full, k

    def correr(self):
        idx = self.full.index
        ahora = (idx[self.k + 1] + pd.Timedelta(minutes=1)).tz_localize("UTC")
        self.e["ex"].precio = float(self.full["open"].iloc[self.k + 1])
        vis = self.full[self.full.index <= ahora.tz_localize(None)]
        return br.run_btc_rangos_real(ahora, self.e["cli"], lambda limit: vis.tail(limit))

    def avanzar(self):
        self.k += 1
        self.e["ex"].jugar_vela(float(self.full["high"].iloc[self.k]))


def motor(entorno):
    est = json.loads((entorno["dir"] / "estado.json").read_text())
    return est, papel.clase_motor(entorno["cfg"]).desde_dict(est["motor"], papel.config_motor(entorno["cfg"]))


def cuentas_cuadran(entorno):
    """USDT y BTC del exchange contra la contabilidad del bot, y cada slot abierto con su venta."""
    ex = entorno["ex"]
    est, m = motor(entorno)
    assert ex.usdt + ex.usdt_lock == pytest.approx(m.usdt_bot() + est["usdt_ajeno"], abs=0.05)
    assert ex.btc + ex.btc_lock == pytest.approx(m.btc_en_slots() + m.holding_btc, abs=1e-6)
    for i, s in enumerate(m.slots, 1):
        if s.abierto:
            o = ex.ordenes[int(est["ordenes"][str(i)]["order_id"])]
            assert o["status"] == "NEW" and o["origQty"] == pytest.approx(s.qty)
            assert o["price"] >= m.piso(s)
    return est, m


def test_arranque_exige_capital_en_spot(entorno):
    entorno["ex"].usdt = 50.0
    full = serie()
    r = Reloj(entorno, full, 40 * 24)
    assert r.correr() is None
    assert not (entorno["dir"] / "estado.json").exists()
    assert entorno["avisos"][-1][0] == "btc_real_alerta"
    entorno["ex"].usdt = 186.66
    assert r.correr()["nuevo"]
    est = json.loads((entorno["dir"] / "estado.json").read_text())
    assert est["usdt_ajeno"] == pytest.approx(186.66 - CFG["capital"])
    assert est["reglas"] == CFG["reglas"] == "lotes_ab"
    deps = pd.read_csv(entorno["dir"] / "depositos.csv")
    assert deps["lote"].tolist() == [0] and deps["monto"].iloc[0] == CFG["capital"]
    assert entorno["avisos"][-1][0] == "btc_real_inicio"


def test_decisiones_iguales_a_la_simulacion_y_cuentas_cuadradas(entorno):
    """Mismas compras y ventas (slot, hora de entrada, hora de salida) que `MotorLotes.vela` sobre
    las mismas velas y los mismos depósitos, con un atrapado reemplazado por un depósito, tramos
    que cumplen sus 3 ciclos y un corte del día 3. Y la contabilidad cuadra con el exchange."""
    full = serie()
    ex = entorno["ex"]
    k0 = int(np.searchsorted(full.index, pd.Timestamp("2024-02-10 00:00"))) - 1  # última cerrada: 09/02 23:00
    reloj = Reloj(entorno, full, k0)
    assert reloj.correr()["nuevo"]
    fin = pd.Timestamp("2024-03-15 00:00")
    while full.index[reloj.k + 1] < fin:
        reloj.avanzar()
        for monto, _ in DEPOSITOS.get(full.index[reloj.k + 1], ()):
            ex.usdt += monto  # el usuario deposita en spot durante esa hora
        res = reloj.correr()
        assert res is not None and not res["pausa"], entorno["avisos"][-1]
        cuentas_cuadran(entorno)
    datos = papel.preparar(full, entorno["cfg"])
    sim = papel.motor_nuevo(entorno["cfg"])
    sim.depositar(CFG["capital"], 0, pd.Timestamp("2024-02-10 00:00"), 40_000.0)
    for t, f in datos[(datos.index >= pd.Timestamp("2024-02-10")) & (datos.index < full.index[reloj.k + 1])].iterrows():
        sim.vela(t, f["open"], f["high"], f["low"], f["close"], bool(f["senal"]), float(f["atr_prev"]),
                 float(f["rango_prev"]), DEPOSITOS.get(t, ()))
    assert sim.st["reemplazos_deposito"] == 1 and sim.st["usdt_sale_ciclos"] > 0, sim.st
    s_ops = pd.DataFrame(sim.operaciones)
    r_ops = pd.read_csv(entorno["dir"] / "operaciones.csv", parse_dates=["entrada_t", "salida_t"])
    assert len(s_ops) > 5
    # la venta real se registra en la corrida siguiente a la vela en que se llenó (+1 h)
    cerradas_sim = s_ops[s_ops["salida_t"] <= full.index[reloj.k]]
    assert len(r_ops) == len(cerradas_sim)
    assert (r_ops["slot"].to_numpy() == cerradas_sim["slot"].to_numpy()).all()
    assert (r_ops["entrada_t"].to_numpy() == cerradas_sim["entrada_t"].to_numpy()).all()
    # (si la vela abre sobre el TP, la orden se llena al colocarla: misma hora que el backtest)
    assert (r_ops["salida_t"] - cerradas_sim["salida_t"].to_numpy()).isin([pd.Timedelta(0), pd.Timedelta(hours=1)]).all()
    assert np.allclose(r_ops["ganancia"], cerradas_sim["ganancia"], rtol=0.05, atol=0.02)

    est, m = cuentas_cuadran(entorno)
    assert m.st["reemplazos_deposito"] == 1 and m.n_cierres == 1
    deps = pd.read_csv(entorno["dir"] / "depositos.csv")
    assert deps["lote"].tolist() == [0, 1, 2, 3]
    assert np.allclose(deps["monto"].iloc[1:], [80.0, 30.0, 100.0])
    assert str(deps["reemplaza"].iloc[1]) not in ("", "nan")
    ordenes = pd.read_csv(entorno["dir"] / "ordenes.csv")
    assert (ordenes["motivo"] == "reemplazo_atrapado").sum() >= 1
    assert (ordenes["motivo"] == "holding").sum() >= 1          # tramos que cumplieron 3 ciclos
    assert m.holding_btc == pytest.approx(sim.holding_btc, rel=0.02)
    mensual = pd.read_csv(entorno["dir"] / "mensual.csv")
    assert len(mensual) == 1 and mensual["depositado"].iloc[0] == pytest.approx(CFG["capital"] + 110, abs=0.01)
    cats = [a[0] for a in entorno["avisos"]]
    assert "btc_real_operaciones" in cats and "btc_real_cierre_mensual" in cats and "btc_real_resumen" in cats
    assert not any(a[1] == "CRITICAL" for a in entorno["avisos"])


def test_el_corte_del_dia_3_no_toca_ordenes(entorno):
    full = serie()
    k = int(np.searchsorted(full.index, pd.Timestamp("2024-02-26 00:00")))
    reloj = Reloj(entorno, full, k)
    reloj.correr()
    while full.index[reloj.k + 1] < pd.Timestamp("2024-03-03 00:00"):
        reloj.avanzar()
        reloj.correr()
    est, _ = motor(entorno)
    antes = dict(est["ordenes"])
    n = len(pd.read_csv(entorno["dir"] / "ordenes.csv"))
    reloj.avanzar()
    reloj.correr()                       # la vela que abre el 03/03 00:00
    est, m = motor(entorno)
    nuevas = pd.read_csv(entorno["dir"] / "ordenes.csv", dtype={"order_id": str}).iloc[n:]
    assert antes and not nuevas["motivo"].isin(["cierre_mensual", "reemplazo_atrapado", "holding"]).any()
    for k, od in antes.items():  # cada venta sigue viva, salvo que se haya llenado o cambiado con el R, como cualquier hora
        sigue = est["ordenes"].get(k, {}).get("order_id") == od["order_id"]
        assert sigue or nuevas[nuevas["order_id"] == od["order_id"]]["motivo"].isin(["tp_lleno", "tp_reemplazo"]).any()
    mensual = pd.read_csv(entorno["dir"] / "mensual.csv")
    assert len(mensual) == 1 and m.n_cierres == 1 and m.ciclo == "2024-03"
    for _ in range(3):
        reloj.avanzar()
        reloj.correr()
    assert len(pd.read_csv(entorno["dir"] / "mensual.csv")) == 1
    cuentas_cuadran(entorno)


def test_deposito_que_no_cubre_al_atrapado_va_al_cuarto_slot(entorno):
    full = serie()
    ex = entorno["ex"]
    k = int(np.searchsorted(full.index, pd.Timestamp("2024-02-10 00:00"))) - 1
    reloj = Reloj(entorno, full, k)
    reloj.correr()
    while full.index[reloj.k + 1] < pd.Timestamp("2024-02-22 07:00"):
        reloj.avanzar()
        reloj.correr()
    _, m = motor(entorno)
    assert any(m.atrapado)
    reloj.avanzar()
    ex.usdt += 30.0
    reloj.correr()
    est, m = cuentas_cuadran(entorno)
    assert any(m.atrapado) and m.st["reemplazos_deposito"] == 0
    cuarto = sum(x["usdt"] for x in m.tr[3] + m.esp[3]) + (m.slots[3].costo if m.slots[3].abierto else 0.0)
    assert cuarto == pytest.approx(30.0, abs=0.5)
    for _ in range(120):                 # el 4.º slot opera con su señal, como un slot más
        reloj.avanzar()
        reloj.correr()
        cuentas_cuadran(entorno)
    assert any(o["clientOrderID"].startswith("BRB4") for o in ex.ordenes.values())


def test_usdt_que_falta_en_la_cuenta_pausa(entorno):
    full = serie()
    reloj = Reloj(entorno, full, 40 * 24)
    reloj.correr()
    entorno["ex"].usdt -= 10.0  # alguien retiró USDT que era del bot
    reloj.avanzar()
    reloj.correr()
    est = json.loads((entorno["dir"] / "estado.json").read_text())
    assert est["pausa"] and "USDT" in est["pausa"]["motivo"]


def test_llenado_parcial_del_atrapado_y_reemplazo(entorno):
    """La venta del atrapado se llenó en parte y llega un depósito: al cancelarla se realiza la
    parte vendida, el resto pasa a holding y las cuentas cuadran."""
    full = serie()
    ex = entorno["ex"]
    k = int(np.searchsorted(full.index, pd.Timestamp("2024-02-10 00:00"))) - 1
    reloj = Reloj(entorno, full, k)
    reloj.correr()
    while full.index[reloj.k + 1] < pd.Timestamp("2024-02-22 07:00"):
        reloj.avanzar()
        reloj.correr()
    est, m = motor(entorno)
    i = next(i for i in range(3) if m.atrapado[i])
    o = ex.ordenes[int(est["ordenes"][str(i + 1)]["order_id"])]
    ex._llenar_venta(o, o["price"], round(o["origQty"] / 2, 6))
    reloj.avanzar()
    ex.usdt += 80.0
    reloj.correr()
    ops = pd.read_csv(entorno["dir"] / "operaciones.csv")
    assert (ops["motivo"] == "tp_parcial").sum() == 1
    est, m = cuentas_cuadran(entorno)
    assert m.st["reemplazos_deposito"] == 1 and not m.atrapado[i]


def test_timeout_al_comprar_se_recupera_por_client_id(entorno):
    full = serie()
    ex = entorno["ex"]
    reloj = Reloj(entorno, full, 40 * 24)
    reloj.correr()
    # avanzar hasta la hora anterior a una compra, y que esa compra dé timeout
    for _ in range(400):
        reloj.avanzar()
        ex.timeout_tras_crear = True
        n = len(ex.ordenes)
        assert reloj.correr() is None or len(ex.ordenes) == n
        if len(ex.ordenes) > n:
            break
        ex.timeout_tras_crear = False
    else:
        raise AssertionError("no hubo compra")
    est = json.loads((entorno["dir"] / "estado.json").read_text())
    assert est["compra_en_curso"] and not est["ordenes"]  # la orden existe pero el bot no la vio
    assert entorno["avisos"][-1][1] == "CRITICAL"
    reloj.avanzar()
    reloj.correr()
    est, m = motor(entorno)
    assert est["compra_en_curso"] is None
    assert sum(s.abierto for s in m.slots) == 1 and est["ordenes"]
    assert ex.btc + ex.btc_lock == pytest.approx(m.btc_en_slots() + m.holding_btc, abs=1e-6)


def test_orden_rechazada_no_abre_el_slot(entorno):
    full = serie()
    ex = entorno["ex"]
    reloj = Reloj(entorno, full, 40 * 24)
    reloj.correr()
    for _ in range(400):
        reloj.avanzar()
        ex.rechazar = 100400
        reloj.correr()
        if ex.rechazar is None:
            break
    est, m = motor(entorno)
    assert est["compra_en_curso"] is None and not est["ordenes"]
    assert not any(s.abierto for s in m.slots)
    assert entorno["avisos"][-1][1] == "CRITICAL"


def test_btc_que_falta_en_la_cuenta_pausa_las_compras(entorno):
    full = serie()
    ex = entorno["ex"]
    reloj = Reloj(entorno, full, 40 * 24)
    reloj.correr()
    _hasta_primera_compra(entorno, full, reloj)
    ex.btc_lock -= 0.0005  # alguien vendió o retiró BTC que era del bot
    reloj.avanzar()
    reloj.correr()
    est = json.loads((entorno["dir"] / "estado.json").read_text())
    assert est["pausa"] and "BTC" in est["pausa"]["motivo"]
    n = len(ex.ordenes)
    for _ in range(72):
        reloj.avanzar()
        reloj.correr()
    compras = [o for o in list(ex.ordenes.values())[n:] if o["side"] == "BUY"]
    assert not compras


def _hasta_primera_compra(entorno, full, reloj, limite=400):
    for _ in range(limite):
        reloj.avanzar()
        reloj.correr()
        est = json.loads((entorno["dir"] / "estado.json").read_text())
        if est["ordenes"]:
            return est
    raise AssertionError("no hubo compra")


def test_estado_ilegible_no_opera(entorno):
    full = serie()
    reloj = Reloj(entorno, full, 40 * 24)
    reloj.correr()
    f = entorno["dir"] / "estado.json"
    f.write_text("{roto", encoding="utf-8")
    n = len(entorno["ex"].ordenes)
    for _ in range(48):
        reloj.avanzar()
        assert reloj.correr() is None
    assert f.read_text(encoding="utf-8") == "{roto"
    assert len(entorno["ex"].ordenes) == n
    assert entorno["avisos"][-1][:2] == ("btc_real_alerta", "CRITICAL")


def test_modo_papel_en_la_config_real_no_corre(entorno):
    entorno["cfg_path"].write_text(json.dumps(dict(entorno["cfg"], modo="papel")), encoding="utf-8")
    full = serie()
    assert Reloj(entorno, full, 40 * 24).correr() is None
    assert not (entorno["dir"] / "estado.json").exists()


def test_redondeo_al_step_y_al_tick():
    from pkg.bingx_spot import Reglas
    r = Reglas("BTC-USDT", 1e-6, 0.01, 0.0001826, 0.5, True, True)
    assert r.qty_abajo(0.0007499999) == "0.000749"
    assert r.qty_abajo(0.000750) == "0.000750"
    assert r.precio_arriba(81234.561) == "81234.57"
    assert r.precio_arriba(81234.56) == "81234.56"


def test_compra_que_nunca_llego_al_exchange_se_descarta(entorno):
    """Corte de red ANTES de que BingX reciba la orden: no existe (100404) y se limpia sin pausar."""
    full = serie()
    reloj = Reloj(entorno, full, 40 * 24)
    reloj.correr()
    est = json.loads((entorno["dir"] / "estado.json").read_text())
    est["compra_en_curso"] = {"slot": 1, "client_id": "BRB1NUNCA", "t": "2024-02-10 00:00:00", "usdt": "60.00",
                              "motivo": "compra"}
    (entorno["dir"] / "estado.json").write_text(json.dumps(est), encoding="utf-8")
    reloj.avanzar()
    reloj.correr()
    est = json.loads((entorno["dir"] / "estado.json").read_text())
    assert est["compra_en_curso"] is None and not est["pausa"]


def test_venta_recien_cancelada_que_el_query_todavia_no_ve(entorno):
    """03/11/2026 00:01 en prod: al reemplazar un TP, BingX canceló la venta y el query siguiente
    contestó 100404 ("order not exist"). La corrida se cayó con el slot sin venta. Ahora se
    reintenta: cada reemplazo sigue y las cuentas cuadran."""
    full = serie()
    ex = entorno["ex"]
    ex.no_existe_tras_cancelar = 2
    reloj = Reloj(entorno, full, 40 * 24)
    reloj.correr()
    for _ in range(10 * 24):
        reloj.avanzar()
        res = reloj.correr()
        assert res is not None and not res["pausa"], entorno["avisos"][-1]
        cuentas_cuadran(entorno)
    ords = pd.read_csv(entorno["dir"] / "ordenes.csv")
    assert (ords["motivo"] == "tp_reemplazo").sum() > 0
    assert (ords.loc[ords["motivo"] == "tp_reemplazo", "estado"] == "CANCELED").all()
    assert not [a for a in entorno["avisos"] if a[1] in ("WARN", "CRITICAL")]


def test_cliente_sin_clave_spot_no_usa_la_de_perpetuos(monkeypatch):
    from pkg.bingx_spot import ErrorExchange
    monkeypatch.delenv("TROBOT_BINGX_SPOT_APIKEY", raising=False)
    monkeypatch.setenv("TROBOT_BINGX_APIKEY", "clave-de-perpetuos")
    with pytest.raises(ErrorExchange):
        ClienteSpot.desde_credenciales()


def test_si_falla_la_compra_de_holding_se_reintenta_sin_perder_el_usdt(entorno):
    full = serie()
    ex = entorno["ex"]
    reloj = Reloj(entorno, full, 40 * 24)
    reloj.correr()
    est, m = motor(entorno)
    m.reserva = 20.0          # como si 10 % de ganancias y tramos retirados sumaran 20 USDT
    est["motor"] = m.a_dict()
    (entorno["dir"] / "estado.json").write_text(json.dumps(est), encoding="utf-8")
    ex.usdt += 20.0
    reloj.avanzar()
    ex.rechazar = 100400      # la primera orden de la corrida es la compra de holding
    assert reloj.correr() is None
    est, m = motor(entorno)
    assert m.monto_holding() == pytest.approx(20.0) and not est["compra_en_curso"]
    reloj.avanzar()
    reloj.correr()
    est, m = cuentas_cuadran(entorno)
    assert m.monto_holding() < 0.01 and m.holding_btc > 0
    assert any(o["clientOrderID"].startswith("BRH") and o["status"] == "FILLED" for o in ex.ordenes.values())


def test_migra_el_estado_v04_de_prod_sin_tocar_las_ordenes(entorno):
    """La copia del estado real en prod del 02/11 (v0.4, 3 slots abiertos con su venta en BingX)
    contra un exchange con esos mismos saldos y órdenes: se migra con respaldo, las órdenes vivas
    siguen y las cuentas cuadran."""
    shutil.copytree(PROD / "real", entorno["dir"])
    antes = json.loads((entorno["dir"] / "estado.json").read_text())
    ex = entorno["ex"]
    ex.usdt, ex.btc, ex.btc_lock = 1.22217460609, 1.444e-06, 0.002395   # saldos leídos de BingX el 02/11
    for k, od in antes["ordenes"].items():
        oid = int(od["order_id"])
        ex.ordenes[oid] = {"orderId": oid, "clientOrderID": od["client_id"], "side": "SELL", "type": "LIMIT",
                           "price": float(od["precio"]), "origQty": float(od["qty"]), "executedQty": 0.0,
                           "cummulativeQuoteQty": 0.0, "fee": 0.0, "feeAsset": "", "status": "NEW"}
    full = serie() * (77_500 / 40_000)
    full.index = pd.date_range("2026-09-26 00:00", periods=len(full), freq="h")
    k = int(np.searchsorted(full.index, pd.Timestamp("2026-11-02 17:00")))  # la corrida de las 18:01
    reloj = Reloj(entorno, full, k)
    r = reloj.correr()
    assert r is not None and not r["pausa"], entorno["avisos"][-3:]
    est, m = cuentas_cuadran(entorno)
    assert est["reglas"] == "lotes_ab" and Path(est["respaldo_v04"]).exists() and Path(est["respaldo_lotes"]).exists()
    assert json.loads((Path(est["respaldo_v04"]) / "estado.json").read_text()) == antes
    assert est["precio_inicio"] == pytest.approx(80877.24)
    assert m.bench_btc == mm._redondear(186.65 * 0.999 / (80877.24 * 1.0005))
    for i in range(3):
        assert m.slots[i].abierto and m.slots[i].qty == antes["motor"]["slots"][i]["qty"]
    assert m.usdt_bot() + est["usdt_ajeno"] == pytest.approx(1.22217460609, abs=0.01)
    assert m.st["realizado"] == pytest.approx(3.62020357, abs=1e-6) and m.ciclo == "2026-10"
    assert entorno["avisos"][0][0] == "btc_real_inicio" and "lotes de 3 ciclos" in entorno["avisos"][0][2]["mensaje_md"]
    for _ in range(36):       # sigue operando, cruza el corte del 03/11 sin tocar los slots
        reloj.avanzar()
        reloj.correr()
        cuentas_cuadran(entorno)
    est, m = motor(entorno)
    mensual = pd.read_csv(entorno["dir"] / "mensual.csv")
    assert len(mensual) == 1 and mensual["realizado"].iloc[0] >= 3.62 - 1e-6
    # cada CSV se puede leer entero (las columnas de equity cambian: el viejo queda aparte)
    for f in entorno["dir"].glob("*.csv"):
        pd.read_csv(f)
    assert len(pd.read_csv(entorno["dir"] / "equity_v04.csv")) == len(pd.read_csv(PROD / "real" / "equity.csv"))
    assert "latente" in pd.read_csv(entorno["dir"] / "equity.csv")


# --- dos grupos, A y B (`MotorAB`, desde el 09/11/2026) ----------------------------------
LOTES = Path(__file__).parent / "datos" / "btc_rangos_lotes_20261110"


def desde_prod_lotes(entorno, crash_desde=None, factor_crash=1.0):
    """El estado real de prod del 10/11 03:01 (lotes, 3 slots abiertos de A con su venta en BingX)
    contra un exchange con los saldos y las órdenes que BingX devolvió en ese momento. Las velas
    se escalan para que la de las 03:00 cierre en 75.087, el precio de esa hora."""
    shutil.copytree(LOTES / "real", entorno["dir"])
    antes = json.loads((entorno["dir"] / "estado.json").read_text())
    ex = entorno["ex"]
    ex.usdt, ex.btc, ex.btc_lock = 1.73892737253001, 1.857e-06, 0.002361
    for od in antes["ordenes"].values():
        oid = int(od["order_id"])
        ex.ordenes[oid] = {"orderId": oid, "clientOrderID": od["client_id"], "side": "SELL", "type": "LIMIT",
                           "price": float(od["precio"]), "origQty": float(od["qty"]), "executedQty": 0.0,
                           "cummulativeQuoteQty": 0.0, "fee": 0.0, "feeAsset": "", "status": "NEW"}
    full = serie(semilla=11)
    full.index = pd.date_range("2026-09-26 00:00", periods=len(full), freq="h")
    k = int(np.searchsorted(full.index, pd.Timestamp("2026-11-10 03:00")))
    full = full * (75_087.0 / float(full["close"].iloc[k]))
    if crash_desde is not None:
        full.loc[full.index >= crash_desde] *= factor_crash
    return antes, full, Reloj(entorno, full, k)


def compras_por_grupo_y_dia(entorno):
    o = pd.read_csv(entorno["dir"] / "ordenes.csv", dtype={"client_id": str})
    o = o[(o["motivo"] == "compra") & (o["ejecutado"] > 0)].copy()
    o["grupo"] = o["slot"].map(lambda n: "A" if n <= 4 else "B")
    o["dia"] = pd.to_datetime(o["ts"], format="ISO8601", utc=True).dt.floor("h").dt.strftime("%Y-%m-%d")
    return o.groupby(["grupo", "dia"]).size()


def test_migra_el_estado_de_lotes_de_prod_y_500_abren_el_grupo_b(entorno):
    antes, full, reloj = desde_prod_lotes(entorno)
    r = reloj.correr()                                   # la corrida de las 04:01: migra
    assert r is not None and not r["pausa"], entorno["avisos"][-3:]
    est, m = cuentas_cuadran(entorno)
    assert est["reglas"] == "lotes_ab" and isinstance(m, ml.MotorAB) and len(m.slots) == 7
    assert json.loads((Path(est["respaldo_lotes"]) / "estado.json").read_text()) == antes
    # las 3 ventas siguen, con la misma cantidad (el TP se repone si cambió el R, como cualquier hora)
    assert {k: od["qty"] for k, od in est["ordenes"].items()} == {k: od["qty"] for k, od in antes["ordenes"].items()}
    assert set(pd.read_csv(entorno["dir"] / "ordenes.csv").iloc[len(pd.read_csv(LOTES / "real" / "ordenes.csv")):]
               ["motivo"]) <= {"tp_reemplazo", "tp_colocada"}
    for i in range(3):
        assert m.slots[i].abierto and m.slots[i].qty == antes["motor"]["slots"][i]["qty"]
    assert not any(m.tr[i] or m.esp[i] or m.slots[i].abierto for i in m.B)
    assert m.dia_grupo == {"A": antes["motor"]["ultimo_dia_entrada"]}
    assert "dos grupos" in entorno["avisos"][0][2]["mensaje_md"]

    reloj.avanzar()
    entorno["ex"].usdt += 500.0                          # el usuario deposita los 500
    reloj.correr()
    est, m = cuentas_cuadran(entorno)
    assert [round(sum(x["usdt"] for x in m.tr[i]), 6) for i in m.B] == [round(500 / 3, 6)] * 3
    assert all(x["lote"] == 1 for i in m.B for x in m.tr[i]) and m.st["grupos"] == 1
    assert all(m.slots[i].abierto for i in range(3))     # A sigue igual, con sus ventas
    deps = pd.read_csv(entorno["dir"] / "depositos.csv")
    assert deps["lote"].tolist() == [1] and deps["monto"].iloc[0] == 500.0
    ops = [a for a in entorno["avisos"] if a[0] == "btc_real_operaciones"]
    assert "abre el grupo B" in ops[-1][2]["mensaje_md"]

    for _ in range(24 * 6):
        reloj.avanzar()
        r = reloj.correr()
        assert r is not None and not r["pausa"], entorno["avisos"][-3:]
        cuentas_cuadran(entorno)
    clientes = [o["clientOrderID"] for o in entorno["ex"].ordenes.values()]
    assert any(c.startswith(("BRB5", "BRB6", "BRB7")) for c in clientes), "B compra"
    assert any(c.startswith(("BRS5", "BRS6", "BRS7")) for c in clientes), "y deja su venta al TP"
    assert (compras_por_grupo_y_dia(entorno) <= 1).all(), "1 compra por día por grupo"
    for f in entorno["dir"].glob("*.csv"):               # los CSV siguen legibles enteros
        pd.read_csv(f)
    assert not any(a[1] == "CRITICAL" for a in entorno["avisos"])


def test_b_libre_cubre_a_los_atrapados_de_a(entorno):
    """Los 500 abren B y enseguida BTC cae 15 %: A se atrapa (−10 % de su entrada) y cada slot de B
    que sigue libre lo cubre. Su venta se cancela, su BTC pasa a holding y el dinero de B pasa a A."""
    _, full, reloj = desde_prod_lotes(entorno, crash_desde=pd.Timestamp("2026-11-10 06:00"), factor_crash=0.85)
    reloj.correr()
    reloj.avanzar()
    entorno["ex"].usdt += 500.0
    reloj.correr()
    _, m0 = motor(entorno)
    hold0 = m0.holding_btc
    for _ in range(6):
        reloj.avanzar()
        reloj.correr()
        cuentas_cuadran(entorno)
    est, m = cuentas_cuadran(entorno)
    assert m.st["reemplazos_grupo"] >= 2, m.st
    ordenes = pd.read_csv(entorno["dir"] / "ordenes.csv")
    canceladas = ordenes[ordenes["motivo"] == "reemplazo_atrapado"]["slot"].tolist()
    assert len(canceladas) == m.st["reemplazos_grupo"] and set(canceladas) <= {1, 2, 3}
    qty_a = {i + 1: m0.slots[i].qty for i in range(3)}
    assert m.holding_btc == pytest.approx(hold0 + sum(qty_a[k] for k in canceladas), abs=2e-6)
    # el dinero de B que cubrió está ahora en el slot de A, con su lote
    assert any(x["lote"] == 1 for k in canceladas for x in m.tr[k - 1] + m.esp[k - 1]) or \
        any(m.slots[k - 1].abierto for k in canceladas)
    txt = "\n".join(a[2]["mensaje_md"] for a in entorno["avisos"] if a[0] == "btc_real_operaciones")
    assert "El grupo B cubre" in txt
    assert not any(a[1] == "CRITICAL" for a in entorno["avisos"])


def test_con_a_y_b_atrapados_el_deposito_manda_a_holding_al_grupo_mas_barato(entorno):
    """90 abren B (30 por slot); B compra; BTC cae 25 % y se atrapan A y B; llegan 20, que no cubren
    a nadie: B, el grupo más barato, pasa a holding (sus ventas se cancelan) y recibe los 20."""
    _, full, reloj = desde_prod_lotes(entorno)
    reloj.correr()
    reloj.avanzar()
    entorno["ex"].usdt += 90.0
    reloj.correr()
    for _ in range(24 * 6):                               # hasta que B tenga al menos un slot comprado
        reloj.avanzar()
        reloj.correr()
        _, m = motor(entorno)
        if any(m.slots[i].abierto for i in m.B) and all(m.slots[i].abierto for i in range(3)):
            break
    assert any(m.slots[i].abierto for i in m.B) and all(m.slots[i].abierto for i in range(3))
    k = reloj.k
    reloj.full.loc[reloj.full.index > reloj.full.index[k]] *= 0.75
    for _ in range(2):
        reloj.avanzar()
        reloj.correr()
    _, m = motor(entorno)
    assert m._atrapado_grupo(m.A) and m._atrapado_grupo(m.B), m.atrapado
    b_abiertos = [i for i in m.B if m.slots[i].abierto]
    hold0, qty_b = m.holding_btc, sum(m.slots[i].qty for i in b_abiertos)
    reloj.avanzar()
    entorno["ex"].usdt += 20.0
    reloj.correr()
    est, m = cuentas_cuadran(entorno)
    assert m.st["grupo_a_holding"] == 1 and all(m.atrapado[i] for i in range(3))
    assert not any(m.slots[i].abierto for i in b_abiertos)
    assert m.holding_btc == pytest.approx(hold0 + qty_b, abs=2e-6)
    canceladas = pd.read_csv(entorno["dir"] / "ordenes.csv").query("motivo == 'reemplazo_atrapado'")["slot"]
    assert sorted(canceladas) == [i + 1 for i in b_abiertos]
    assert any(x["lote"] == 2 for i in m.B for x in m.tr[i] + m.esp[i]), "B recibe los 20"
    txt = "\n".join(a[2]["mensaje_md"] for a in entorno["avisos"] if a[0] == "btc_real_operaciones")
    assert "el grupo más barato" in txt
    assert not any(a[1] == "CRITICAL" for a in entorno["avisos"])


# --- aviso de retiro a la wallet fría (01/12/2026) ------------------------------------------
def test_red_retiro_lee_la_red_btc_de_la_respuesta_de_bingx():
    cli = ClienteSpot(transporte=lambda *a: {"code": 0, "msg": "", "data": red_retiro_bingx()})
    assert cli.red_retiro("BTC", "BTC") == {"comision": 0.00005, "minimo": 0.000056, "habilitado": True}
    with pytest.raises(br.ErrorExchange):
        cli.red_retiro("BTC", "LIGHTNING")
    sin_comision = red_retiro_bingx()
    sin_comision[0]["networkList"][0]["withdrawFee"] = ""
    with pytest.raises(br.ErrorExchange):
        ClienteSpot(transporte=lambda *a: {"code": 0, "data": sin_comision}).red_retiro("BTC", "BTC")


def correr_hasta_las(reloj, hora_utc):
    while True:
        reloj.avanzar()
        reloj.correr()
        if reloj.full.index[reloj.k + 1].hour == hora_utc:
            return


def avisos_retiro(entorno):
    return [a[2]["mensaje_md"] for a in entorno["avisos"] if a[0] == "btc_real_retiro"]


def test_avisa_pasar_el_holding_a_la_wallet_fria_una_vez_por_dia(entorno):
    """Con 0,006 BTC de holding en spot y la comisión de BingX (0,00005 BTC, 0,83 %), avisa desde la
    hora del resumen, una sola vez en el día. El monto sale de la cuenta, no del BTC de los slots."""
    _, full, reloj = desde_prod_lotes(entorno)
    entorno["ex"].btc += 0.006
    reloj.correr()
    correr_hasta_las(reloj, 11)
    assert avisos_retiro(entorno) == [], "antes de la hora del resumen no avisa"
    correr_hasta_las(reloj, 15)
    txt = avisos_retiro(entorno)
    assert len(txt) == 1, txt
    assert "0,006001 BTC" in txt[0] and "0,83 %" in txt[0] and "0,00005000 BTC" in txt[0]
    est, _ = motor(entorno)
    assert est["ultimo_aviso_retiro"] == str(reloj.full.index[reloj.k + 1].date())
    assert not any(a[1] == "CRITICAL" for a in entorno["avisos"])


def test_no_avisa_con_poco_holding_ni_con_la_comision_alta(entorno):
    _, full, reloj = desde_prod_lotes(entorno)
    reloj.correr()
    correr_hasta_las(reloj, 14)
    assert avisos_retiro(entorno) == [] and entorno["ex"].consultas_retiro == 0, "poco holding: ni consulta"
    entorno["ex"].btc += 0.006
    entorno["ex"].comision_retiro = "0.0001"            # 1,67 % del monto, sobre el 1 % de la regla
    correr_hasta_las(reloj, 16)
    assert avisos_retiro(entorno) == [] and entorno["ex"].consultas_retiro >= 2


def test_sin_el_dato_de_la_comision_no_avisa_y_la_corrida_sigue(entorno):
    _, full, reloj = desde_prod_lotes(entorno)
    entorno["ex"].btc += 0.006
    entorno["ex"].redes_retiro_caidas = True
    reloj.correr()
    correr_hasta_las(reloj, 13)
    assert avisos_retiro(entorno) == []
    assert not any(a[1] == "CRITICAL" for a in entorno["avisos"])
    est, _ = motor(entorno)   # el BTC agregado no es del bot: las cuentas no cuadran a propósito
    assert "ultimo_aviso_retiro" not in est and not est.get("pausa")
    entorno["ex"].redes_retiro_caidas = False             # vuelve: avisa en la hora siguiente
    correr_hasta_las(reloj, 14)
    assert len(avisos_retiro(entorno)) == 1


def test_con_el_minimo_justo_la_comision_de_1_por_ciento_avisa(entorno):
    corrida = br.Corrida(entorno["cfg"], {}, None, ClienteSpot(transporte=entorno["ex"]), None,
                         pd.Timestamp("2026-12-05 12:01", tz="UTC"))
    txt = corrida.aviso_retiro({"btc": 0.009517, "btc_libre": 0.005, "btc_slots": 0.004517}, 60_000.0)
    assert txt is not None and "1,00 %" in txt and "llega a 0,0050 BTC" in txt


@pytest.mark.parametrize("dia, avisa", [("2026-12-27", True), ("2026-12-20", False), ("2026-11-27", False)])
def test_en_la_ultima_semana_del_trimestre_avisa_aunque_no_llegue_al_minimo(entorno, dia, avisa):
    cli = ClienteSpot(transporte=entorno["ex"])
    corrida = br.Corrida(entorno["cfg"], {}, None, cli, None, pd.Timestamp(f"{dia} 12:01", tz="UTC"))
    sal = {"btc": 0.007, "btc_libre": 0.003, "btc_slots": 0.004}
    txt = corrida.aviso_retiro(sal, 60_000.0)
    assert (txt is not None) == avisa
    if avisa:
        assert "cierra el trimestre" in txt and "0,003000 BTC" in txt and "más que el 1,0 %" in txt


def test_el_freno_es_un_porcentaje_de_lo_depositado():
    assert CFG["pausa_si_neto_menor_pct_depositado"] == 25.0 and "pausa_si_neto_menor_usdt" not in CFG
    # al corte del 03/12/2026 había 879,97 depositados (186,65 + 499,99 + 193,33): el −130,73 no pausa
    assert br.limite_pausa(CFG, 879.97) == pytest.approx(-219.9925)
    assert br.limite_pausa(CFG, 879.97) < -130.73 < -45
    assert br.limite_pausa({}, 879.97) is None


@pytest.mark.parametrize("pct", [0.0, 100.0])
def test_el_corte_pausa_segun_lo_depositado(entorno, pct):
    """Con 0 % pausa si el acumulado del corte es negativo; con 100 % no pausa nunca. El límite
    sale de lo depositado al cortar, capital inicial incluido."""
    cfg = dict(entorno["cfg"], pausa_si_neto_menor_pct_depositado=pct)
    entorno["cfg_path"].write_text(json.dumps(cfg), encoding="utf-8")
    full = serie()
    k = int(np.searchsorted(full.index, pd.Timestamp("2024-02-26 00:00")))
    reloj = Reloj(entorno, full, k)
    reloj.correr()
    while full.index[reloj.k + 1] <= pd.Timestamp("2024-03-03 00:00"):
        reloj.avanzar()
        reloj.correr()
    est, m = motor(entorno)
    mensual = pd.read_csv(entorno["dir"] / "mensual.csv")
    assert len(mensual) == 1 and m.st["depositado"] == pytest.approx(CFG["capital"])
    acum = float(mensual["neto"].sum())
    assert bool(est.get("pausa")) == (acum < -pct / 100 * CFG["capital"])
    if est.get("pausa"):
        assert "depositados" in est["pausa"]["motivo"]


def test_ciclo_en_curso_es_el_corte_sin_tocar_nada(entorno):
    """La fila del ciclo en curso es la misma que el corte daría a ese precio, no cambia el motor,
    y el resumen diario la muestra con el acumulado contra el freno."""
    full = serie()
    k = int(np.searchsorted(full.index, pd.Timestamp("2024-02-10 00:00"))) - 1
    reloj = Reloj(entorno, full, k)
    reloj.correr()
    while full.index[reloj.k + 1] < pd.Timestamp("2024-03-08 00:00"):
        reloj.avanzar()
        for monto, _ in DEPOSITOS.get(full.index[reloj.k + 1], ()):
            entorno["ex"].usdt += monto
        reloj.correr()
    est, m = motor(entorno)
    assert m.n_cierres == 1 and m.ciclo == "2024-03"
    antes = json.dumps(m.a_dict(), sort_keys=True)
    c = m.ciclo_en_curso(41_000.0)
    assert json.dumps(m.a_dict(), sort_keys=True) == antes
    corte = m.corte_mensual(pd.Timestamp("2024-03-08"), 41_000.0)
    for k_ in ("realizado", "atrapadas_costo", "latente", "neto", "depositado", "capital_inicio", "ciclo"):
        assert c[k_] == corte[k_], k_
    _, m = motor(entorno)
    meses = pd.read_csv(entorno["dir"] / "mensual.csv")
    txt = br.mensaje_resumen_md(entorno["cfg"], est, m, 41_000.0, 0.02, pd.DataFrame(), meses)
    assert "*Ciclo 2024-03 en curso* (desde 2024-03-03)" in txt
    limite = br.limite_pausa(entorno["cfg"], m.st["depositado"])
    assert f"el freno pausa bajo {br._signo(limite, 0)}" in txt
    assert f"Acumulado si cortara hoy {br._signo(float(meses['neto'].sum()) + c['neto'])}" in txt


# --- costo del holding en el aviso de retiro (13/12/2026) ----------------------------------------
_COLS = ["ts", "slot", "motivo", "order_id", "side", "ejecutado", "quote", "precio_medio", "fee", "fee_asset"]


def _ordenes_holding(tmp_path=None):
    """Como en `ordenes.csv` de prod: la compra del slot 2 consultada dos veces, una compra vieja del
    slot 2 que se vendió al TP, el atrapado que se libera con su venta cancelada y una compra de
    holding (slot 0) con la comisión en USDT."""
    filas = [
        ("2026-11-01T01:01", 2, "compra", "10", "BUY", 0.001, 70.0, 70_000.0, 1e-6, "BTC"),
        ("2026-11-02T01:01", 2, "tp_lleno", "11", "SELL", 0.000999, 71.0, 71_071.0, 0.071, "USDT"),
        ("2026-11-03T01:01", 2, "compra", "12", "BUY", 0.002, 120.0, 60_000.0, 2e-6, "BTC"),
        ("2026-11-03T01:01", 2, "compra_recuperada", "12", "BUY", 0.002, 120.0, 60_000.0, 2e-6, "BTC"),
        ("2026-11-03T01:01", 2, "tp_colocada", "13", "SELL", 0.0, 0.0, 0.0, float("nan"), ""),
        ("2026-11-20T01:01", 2, "reemplazo_atrapado", "13", "SELL", 0.0, 0.0, 0.0, 0.0, "USDT"),
        ("2026-11-21T01:01", 0, "holding", "14", "BUY", 0.0005, 25.0, 50_000.0, 0.025, "USDT"),
    ]
    df = pd.DataFrame(filas, columns=_COLS)
    if tmp_path is not None:   # el ciclo guardar → leer, con los ids como texto
        f = tmp_path / "ordenes.csv"
        df.to_csv(f, index=False)
        df = pd.read_csv(f, dtype={"order_id": str})
    return df


def _motor_holding(btc=0.002498, gastado=25.025, base=120.0):
    from types import SimpleNamespace
    return SimpleNamespace(holding_btc=btc, st={"holding_gastado": gastado, "base_atrapadas": base})


def test_comisiones_de_bingx_cuentan_cada_orden_una_vez(tmp_path):
    com = br.comisiones_bingx(_ordenes_holding(tmp_path))
    # compras: 1e-6×70.000 + 2e-6×60.000 (consultada dos veces) + 0,025 USDT; ventas: 0,071
    assert com["compras"] == pytest.approx(0.07 + 0.12 + 0.025)
    assert com["ventas"] == pytest.approx(0.071)
    assert br.comisiones_bingx(pd.DataFrame())["total"] == 0.0


def test_costo_del_holding_sale_del_motor_y_cuadra_con_las_ordenes(tmp_path):
    c = br.costo_holding(_motor_holding(), _ordenes_holding(tmp_path))
    assert c["usdt"] == pytest.approx(145.025)
    assert c["precio"] == pytest.approx(145.025 / 0.002498)
    # sólo la compra del atrapado (la última del slot 2 antes del reemplazo) y la de holding
    assert c["comision"] == pytest.approx(0.12 + 0.025)
    assert c["usdt_ordenes"] == pytest.approx(c["usdt"])
    assert br.costo_holding(_motor_holding(btc=0.0), _ordenes_holding()) is None


def _aviso(entorno, m, monkeypatch, tmp_path, ordenes):
    monkeypatch.setattr(br, "OUT_DIR", tmp_path)
    if ordenes is not None:
        ordenes.to_csv(tmp_path / "ordenes.csv", index=False)
    corrida = br.Corrida(entorno["cfg"], {}, m, ClienteSpot(transporte=entorno["ex"]), None,
                         pd.Timestamp("2026-12-05 12:01", tz="UTC"))
    return corrida.aviso_retiro({"btc": 0.004498, "btc_libre": 0.002498, "btc_slots": 0.002}, 40_000.0)


def test_el_aviso_de_retiro_trae_el_costo_promedio_y_las_comisiones(entorno, monkeypatch, tmp_path):
    entorno["cfg"].update(retiro_minimo_btc=0.002, retiro_comision_max_pct=5.0)   # 0,00005 es el 2 %
    txt = _aviso(entorno, _motor_holding(), monkeypatch, tmp_path, _ordenes_holding())
    assert txt.startswith("*Dinero real.* 🧊 *Pasa 0,002498 BTC a la wallet fría.*")
    assert "retira *0,002498 BTC* de spot" in txt and "llegan *0,002448 BTC*" in txt and "~2,00 USDT" in txt
    assert "los 0,002000 BTC restantes están bloqueados" in txt
    assert "Precio promedio: *58.056 USDT por BTC* (hoy 40.000, −31,1 %)" in txt
    assert "comisiones de compra (0,14 USDT): no las sumes" in txt
    assert "USDT puestos: 145,03 (= 0,002498 BTC × 58.056); hoy valen 99,92 (−45,11 USDT)" in txt
    assert "con la comisión del retiro: 59.242 USDT" in txt
    assert "desde el inicio del bot: 0,29 USDT (compras 0,21 · ventas 0,07)" in txt
    assert "no cuadra" not in txt


def test_el_aviso_marca_cuando_las_ordenes_no_cuadran_y_sale_sin_ordenes(entorno, monkeypatch, tmp_path):
    entorno["cfg"].update(retiro_minimo_btc=0.002, retiro_comision_max_pct=5.0)
    txt = _aviso(entorno, _motor_holding(base=200.0), monkeypatch, tmp_path, _ordenes_holding())
    assert "no cuadra" in txt
    txt = _aviso(entorno, _motor_holding(), monkeypatch, tmp_path / "x", None)   # sin ordenes.csv
    assert "Precio promedio" in txt and "desde el inicio del bot: 0,00 USDT" in txt
