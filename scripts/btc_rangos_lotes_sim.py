"""Bot BTC por rangos con lotes de 4 ciclos y reemplazo de atrapados (27/10/2026).

Pedido del usuario: cada depósito de USDT es un lote que se reparte entre los 3 slots. Cada
tramo hace como máximo 4 ciclos (compra → venta con ganancia) y después su capital original
compra BTC para holding (subcuenta → billetera fría). La ganancia es del bot: 90 % se
reinvierte en los slots, 10 % compra BTC para holding (G4). No hay corte el día 3: un slot
queda atrapado por caída o por tiempo, y se reemplaza cuando entra USDT que cubre su costo; si
el USDT no alcanza, opera como un 4.º slot temporal hasta que cubra a un atrapado.

FIJADO ANTES DE CORRER (respuestas del usuario del 27/10):
- 4 ciclos por tramo; 3 slots compartidos (cada slot guarda una lista de tramos); 1 entrada
  por día en total; entrada E4_0.5 y salida S4_0.75 con piso de costo, como el bot real.
- Atrapado: al cierre, un slot abierto con close ≤ entrada × 0,90 o ≥ 30 días abierto. Es
  pegajoso (sale sólo si vende o si lo reemplazan) y mantiene su TP.
- Depósito con atrapados: reemplaza al atrapado más barato que cubra por sí solo; el BTC del
  atrapado pasa a holding (costo de atrapada = costo − qty × precio). El sobrante sigue la
  misma regla; lo que no cubre va al 4.º slot. Sin atrapados, el depósito va en tercios a los
  slots 1-3 (si un slot está abierto, su tercio espera y entra con la próxima entrada).
- 4.º slot: cerrado y con USDT ≥ costo de un atrapado → lo reemplaza (sus tramos se mudan con
  sus ciclos). Sin atrapados, sus tramos se reparten en tercios entre los slots 1-3.
- Variante B (`espera_cuenta`, agregada después de ver la A): el hueco de la regla es qué pasa
  con los depósitos si el 4.º slot está abierto. En la A esperan a que venda (en un calendario,
  10.561 USDT ociosos 2 años con el 4.º abierto desde 2021). En la B el USDT que espera en el
  4.º cuenta para reemplazar a un atrapado aunque el 4.º esté abierto, y sin atrapados se
  reparte en tercios de inmediato.
- Los tramos que cumplen 4 ciclos y el 10 % de la ganancia compran BTC de holding a la
  apertura de la vela siguiente, a mercado, cuando suman al menos la orden mínima (15 USDT).
- Depósitos: cada ciclo mensual (día 3 → día 3), total U(100, 900) en 1-3 compras de ≥ 50
  USDT, cada una en una vela al azar del ciclo. 200 calendarios.
- Comparaciones, con los mismos depósitos: (1) DCA puro: cada depósito compra BTC en su vela;
  (2) regla actual: `Motor` A · E4_0.5 · S4_0.75 · G4 con reposición parcial, capital inicial
  = depósitos del primer ciclo y el DCA del día 3 = los del ciclo que empieza; (3) placebo:
  las reglas nuevas con entradas al azar a la frecuencia de la señal, 50 calendarios.
- Períodos: continuo 2021-01-03 → 2026-10-03, y de cero 2021-01-03 → 2024-01-03 y
  2024-01-03 → 2026-10-03.
- Costos: comisión 0,1 % y slippage 0,05 % por lado; step 1e-6 BTC.

MEJORAS (28/10/2026), fijadas antes de correr (plan aprobado por el usuario):
- Ciclos por lote ∈ {1, 2, 4} (`b1`, `b2`, `b4`; `b4` = variante B). `b3` se agregó el 02/11, cuando el usuario eligió 3 ciclos para el real (informativo, no decide). Motivo: medido contra el
  precio del día de su depósito, la entrada atrapada sale igual que el DCA en la 1.ª compra del
  dinero (−0,1 %) y empeora con cada ciclo previo (+2,6 / +4,9 / +8,8 % tras 1 / 2 / 3).
- Filtro de tendencia a los depósitos (`fb1`, `fb2`, `fb4`): ventana COMPRA si el último cierre
  diario está sobre la media de 100 días (regla T1 de `pkg/btc_alertas.py`, `rr.regimen_compra`).
  En VENTA el depósito espera en una reserva que no opera (el DCA compra igual ese día) y en la
  primera vela de COMPRA entra al bot como lote. Las entradas del bot no se bloquean.
- `dca_filtro`: el filtro sin bot (en COMPRA compra al instante; en VENTA espera). También con
  velas diarias 2017-12-03 → 2026-10-03 (`d_*`), para sumar la caída de 2018.
- Placebos (50): `b*` con entradas al azar; `fb*` y `dca_filtro` con la serie de ventanas
  desplazada en el tiempo un número de días al azar (conserva cuánto tiempo pasa en VENTA y
  cuántos cambios hay, no cuándo).
- Pasa si cumple todo: (1) mediana de la ventaja de BTC > 0 en 2021-2023 y en 2024-2026 (y en
  2017-2020 para `dca_filtro`); (2) gana en ≥ 60 % de los calendarios en cada tramo; (3) su
  mediana supera al percentil 90 de su placebo en el continuo; (4) ningún mes explica más del
  50 % de los aumentos de ventaja (mediana entre calendarios).

GRUPOS PARALELOS (09/11/2026), fijado antes de correr (pedido del usuario: que un depósito compre
BTC, haga sus ciclos y pase a holding aunque los 3 slots estén abiertos, en vez de esperar):
- `gp3` = `b3` (lotes de 3 ciclos, la regla del real) más esto: el depósito primero reemplaza a
  los atrapados que cubre, como hoy. Si con el resto el grupo A (slots 1-3) está entero libre, va
  en tercios a A, como hoy; si algún slot de A está abierto, el resto abre un grupo propio de 3
  slots en tercios (reusa uno ya terminado si hay). El 4.º slot deja de recibir depósitos.
- Grupo paralelo: misma señal y mismo TP. Cada slot hace 3 ciclos y después todo su USDT compra
  BTC de holding: el capital más el 90 % de la ganancia, que se queda en el slot (default del
  usuario: "la ganancia del grupo B pasa a holding con él"); el 10 % va a holding como siempre.
  Se atrapa con la misma regla (−10 % o 30 días), espera con su TP y lo reemplaza el primer
  depósito que lo cubra (su BTC pasa a holding), igual que a uno de A.
- 1 compra por día entre todos los slots (default del usuario). Entre los libres entra el que
  lleva más tiempo esperando; en `b3` entra el de número más bajo, pero con grupos ese orden deja
  sin turno a los slots nuevos cada vez que uno de A está libre.
- Placebo `placebo_gp3`: las mismas reglas con entradas al azar.
- Decide (criterio prometido al usuario): pasa si la mediana de la diferencia pareada gp3 − b3 de
  la ventaja de BTC contra el DCA (mismo calendario) es > 0 en 2021-2023 Y en 2024-2026. Los 4
  criterios contra el DCA se informan igual.
- RESULTADO gp3: NO PASA (−0,55 pp contra b3; 2021-2023 +0,16, 2024-2026 −0,67). El USDT ocioso
  sube de 25 % a 54 %: la compra diaria compartida no alcanza (señal el 80 % de los días, 9 compras
  por grupo, hasta 22-34 grupos a la vez, 32 días medianos del depósito a holding).
- `gpi3` (EXPLORATORIO, agregado DESPUÉS de ver gp3, a pedido del usuario): igual a gp3, pero cada
  grupo (A con el 4.º, y cada grupo paralelo) tiene su propio límite de 1 compra por día, así que
  cada depósito opera como un bot independiente de 3 slots. Mismo criterio de decisión. Por ser un
  segundo intento sobre los mismos datos, si pasa no alcanza para el real sin confirmarlo en papel.
- RESULTADO gpi3: NO PASA (−0,62 pp contra b3; 2021-2023 −0,65, 2024-2026 +0,04). El ocioso baja a
  40 %, pero sigue arriba del 25 % de b3: cada grupo necesita sus propias compras, mientras que en
  b3 el depósito agranda los slots que ya existen.
- `gc3` CASCADA (EXPLORATORIO, 3.er intento sobre los mismos datos, regla del usuario del 09/11):
  - Los grupos (A = slots 1-3, B, C…) funcionan como A en b3: depósitos en tercios (si un slot
    está abierto, su tercio espera y entra con su próxima compra), 3 ciclos por lote y después
    holding, 90 % de la ganancia reinvertida en tercios en el mismo grupo y 10 % a holding.
  - Los atrapados (−10 % o 30 días) NO se reemplazan: esperan su TP con su BTC.
  - Un grupo está atrapado si tiene al menos un slot atrapado. Cada depósito va al primer grupo
    no atrapado (A, B, C…); si todos lo están, se abre uno nuevo. Si A se destraba, vuelve a A.
  - Nunca queda USDT esperando detrás de un slot atrapado: al atraparse, lo que tenía en espera
    se muda en tercios al grupo activo (lo mismo con la ganancia que le tocaría).
  - 1 compra por día POR GRUPO (como gpi3); dentro del grupo, el slot de número más bajo.
  - Mismo criterio de decisión contra b3. Si pasa, igual hay que confirmarlo en papel.
  - RESULTADO gc3: NO PASA, la peor de todas (−2,91 % contra el DCA; −1,67 pp contra b3, gana en 0 %
    de 200 calendarios; ni siquiera supera al p90 de su placebo, −2,74). El ocioso baja a 8 %, pero
    hace 3.216 operaciones contra 538: cada venta al TP pasa BTC a USDT por +~1,5 % y, si BTC sigue
    subiendo, recomprar da menos BTC. Llega a 98 slots atrapados a la vez; el peor espera 847 días.
    Patrón de todas las variantes: cuanto más dinero pasa por el ciclo compra → TP, peor contra el DCA.
- `gr3` GRUPOS CON REEMPLAZO (EXPLORATORIO, 4.º intento, reglas del usuario del 09/11, fijadas antes
  de correr; plan en ~/.claude/plans/1-si-lo-cubre-reflective-turing.md):
  - A (slots 1-3 y el 4.º) es b3. Como máximo hay dos grupos: A y B.
  - Depósito: (1a) reemplaza a cada atrapado que cubre por sí solo, de A o de B, del más barato al
    más caro (su BTC a holding). Con el resto:
    - si quedan atrapados sin cubrir y A y B están los dos atrapados (≥ 1 slot atrapado cada uno),
      el grupo más barato (suma del costo de sus atrapados) pasa a holding: sus atrapados van a
      holding sin importar el monto, y el resto entra en tercios a ese grupo;
    - si quedan atrapados sin cubrir y no están los dos grupos atrapados: (1b) el 4.º slot, como b3;
    - sin atrapados: con A entero libre, en tercios a A; con algún slot de A abierto, a B en
      tercios (lo abre, o lo reusa si terminó); si B ya está ocupado, al grupo con menos slots
      abiertos (empate: A) y el tercio de un slot abierto espera, como en b3.
  - (2c) Un slot de B libre cuyo USDT cubre a un atrapado de A lo reemplaza: el BTC de A a holding
    y los tramos de B se mudan a ese slot con sus ciclos contados. Se revisa en cada vela.
  - B: misma señal y TP; 1 compra por día por grupo (A con el 4.º es un grupo). El 90 % de la
    ganancia queda en el slot de B y se reinvierte con él, el 10 % a holding. Cuando un slot de B ya
    no tiene tramos de lote (el lote hizo 3 ciclos y su capital fue a holding), la ganancia
    acumulada sale hacia A con la ruta de la ganancia de b3: reemplaza a un atrapado que cubre, si
    no al 4.º slot si hay atrapados, si no en tercios a A.
  - Mismo criterio de decisión contra b3. Si pasa, va a papel antes que al real.
  - RESULTADO gr3: NO PASA, empata con b3 (−1,12 % contra el DCA; pareado contra b3 +0,11 pp en el
    continuo, −0,04 en 2021-2023 y +0,09 en 2024-2026, con p10/p90 de ±1 pp: ruido). Logra lo que
    buscaba el usuario: atrapados a la vez máx. 6 (gc3: 98), ocioso 21 % (b3: 25 %), trading neto
    +263 USDT (b3: +232). Pero no cambia el BTC final, y su mediana queda bajo el p90 del placebo.
- `grinf` (EXPLORATORIO, 5.º intento, regla del usuario del 09/11, fijada antes de correr): gr3 SIN
  límite de ciclos. El capital de los depósitos se queda en el bot y crece con el 90 % de la
  ganancia; a holding van sólo el 10 % de la ganancia y el BTC de los atrapados reemplazados
  (por depósito, por el 4.º, por B o por el grupo más barato). Lo que sobra del depósito después
  de cubrir atrapados agranda el bot (A o B, como gr3). Los slots crecen, así que cubrir a un
  atrapado cuesta cada vez más: se mide cuántas veces el depósito no alcanza.
  `binf` (referencia, no decide): b3 sin límite de ciclos, para separar el efecto de los ciclos
  del de los grupos. Mismo criterio de decisión de grinf contra b3.
  - RESULTADO grinf: NO PASA, muy lejos (−9,15 % contra el DCA; −7,95 pp contra b3, gana en 0 % de 200).
    El bot llega a tener el 64 % de lo depositado (22.159 de 34.742 USDT) en vez de pasarlo a BTC; el
    slot más grande llega a 6.638 USDT y los atrapados a 19.429, que los depósitos (≤ 900/mes) no
    cubren: el grupo más barato pasa a holding 25 veces. Trading neto +3.424 USDT, pero en BTC
    pierde. binf (sin grupos) es peor: −18,86 %. El límite de 3 ciclos es lo que protege el BTC.

CAPITAL OBJETIVO (10/11/2026), fijado antes de correr (plan aprobado por el usuario; objetivo del
usuario: más ingreso en USDT, el depósito espera la señal y el atrapado espera un depósito):
- Diagnóstico previo (exploratorio, 40 calendarios): con costos en cero `b3` empata con el DCA
  (+0,03 %); el ingreso neto es ~6-8 % anual del capital que opera en b3, gr3 y 6 ciclos, y lo que
  cambia entre variantes es cuánto capital queda en el bot. `gk` hace explícita esa perilla.
- `gkK` (K = 300, 600, 1200): 3 slots y el 4.º, como b3, pero sin límite de ciclos y con un capital
  de trabajo fijo K. Capital libre = los tramos de los slots no atrapados más lo que espera.
  - Depósito: (1) reemplaza a cada atrapado que cubre por sí solo, como b3; (2) completa el capital
    libre hasta K: con atrapados sin cubrir va al 4.º slot (que los reemplaza cuando llega a su
    costo), sin atrapados va a los slots 1-3 en proporción a lo que le falta a cada uno para K/3;
    (3) el resto compra BTC de holding en la vela siguiente, sin ciclos.
  - Ganancia: repone el capital libre hasta K con la misma ruta (así el bot paga a sus atrapados
    antes de pagar ingreso); lo que excede K sale a una caja de ingreso en USDT que no opera. No
    hay 10 % a holding.
  - Si un atrapado vende solo a su TP después de que el capital se completó por otro lado, el
    capital libre pasa de K: el exceso sale en esa venta, de los slots cerrados (primero el 4.º). Lo
    que vino de depósitos compra holding y lo que vino de ganancia va a la caja de ingreso.
    (Corrección del 10/11: la primera corrida no tenía esta salida y el capital subía a 1.300-3.400
    en vez de quedarse en K; se corrigió para cumplir la regla ya fijada y se volvió a correr.)
  - Misma señal, mismo TP, mismo atrapado (−10 % o 30 días) y 1 compra por día.
- Comparación principal: `gk600` contra `gr3` (capital mediano de gr3: ~600), mismo calendario.
  Pasa si cumple todo: (1) el ingreso neto (realizado − atrapadas − latente) pareado contra gr3 es
  > 0 en 2021-2023 y en 2024-2026; (2) el costo por USDT de ingreso (patrimonio perdido contra el
  DCA ÷ ingreso neto, medianas del continuo) es ≤ el de gr3; (3) la mediana del ingreso neto supera
  al p90 de su placebo; (4) ningún mes explica más del 50 % de los aumentos del neto.
- K no se optimiza: 300 y 1200 dan la tabla ingreso ↔ BTC. Se informa igual el BTC contra el DCA,
  los meses negativos, los peores 12 meses y los atrapados. El real no se toca.

Uso: python3 scripts/btc_rangos_lotes_sim.py [--procesos 8] [--semillas 200] [--prueba] [--mensual 3]
     [--variantes actual,b3,gp3]
"""
from __future__ import annotations

import argparse
import importlib.util
from functools import partial
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "archivos" / "btc_rangos" / "lotes_sim"

_spec = importlib.util.spec_from_file_location("v04", REPO / "scripts" / "btc_rangos_v04.py")
v04 = importlib.util.module_from_spec(_spec)
sys.modules["v04"] = v04
_spec.loader.exec_module(v04)
rr, mm = v04.rr, v04.mm
ml = v04.bt._cargar("btc_rangos_lotes")  # el motor de lotes, el mismo del papel y del real
MotorLotes, PERM = ml.MotorLotes, ml.PERM


class MotorGrupos(MotorLotes):
    """`gp`: un depósito que encuentra abierto algún slot de A abre su propio grupo de 3 slots
    (índices 4+), que hacen sus ciclos y pasan a holding con su ganancia. Ver el docstring."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.grupos: list = []      # índices de los slots de cada grupo paralelo
        self.libre_desde: list = [pd.Timestamp.min] * ml.N_SLOTS
        self.max_grupos = 0
        self.st["grupos"] = 0

    def _indices(self):
        return [0, 1, 2] + [i for g in self.grupos for i in g]

    def _grupo_terminado(self, g) -> bool:
        return all(not self.slots[i].abierto and not self.tr[i] and not self.esp[i] for i in g)

    def _nuevo_grupo(self, t: pd.Timestamp) -> list:
        g = next((g for g in self.grupos if self._grupo_terminado(g)), None)
        if g is None:
            base = len(self.slots)
            for _ in range(3):
                self.slots.append(mm.Slot(nominal=0.0))
                self.tr.append([])
                self.esp.append([])
                self.atrapado.append(False)
                self.libre_desde.append(t)
            g = [base, base + 1, base + 2]
            self.grupos.append(g)
        for i in g:
            self.libre_desde[i] = t
        return g

    def _atrapados(self):
        return sorted((i for i in self._indices() if self.atrapado[i]), key=lambda i: self.slots[i].costo)

    def marcar_atrapados(self, t_cierre: pd.Timestamp, c: float):
        for i in self._indices():
            s = self.slots[i]
            if s.abierto and not self.atrapado[i] and (
                    c <= s.entrada * (1 - self.caida) or t_cierre - s.desde >= pd.Timedelta(days=self.dias)):
                self.atrapado[i] = True
                self.st["n_atrapadas"] += 1

    def asignar(self, usdt: float, lote: int, t: pd.Timestamp, precio: float, t0: pd.Timestamp, p0: float):
        resto = usdt
        for i in self._atrapados():
            costo = self.slots[i].costo
            if resto + 1e-9 >= costo:
                self._reemplazar(i, [{"lote": lote, "usdt": costo, "ciclos": 0, "t0": t0, "p0": p0}], t, precio,
                                 "deposito")
                resto -= costo
        if resto <= 1e-9:
            return
        tramo = {"lote": lote, "usdt": resto / 3, "ciclos": 0, "t0": t0, "p0": p0}
        if not any(self.slots[k].abierto for k in range(3)):
            self._tercios({**tramo, "usdt": resto})
            return
        for i in self._nuevo_grupo(t):
            self._add(i, dict(tramo))
        self.st["grupos"] += 1
        self.max_grupos = max(self.max_grupos, sum(not self._grupo_terminado(g) for g in self.grupos))

    def _reemplazar(self, i: int, nuevos: list, t: pd.Timestamp, precio: float, via: str):
        super()._reemplazar(i, nuevos, t, precio, via)
        self.libre_desde[i] = t

    def cerrar_con_fill(self, i: int, t: pd.Timestamp, neto: float, precio: float, motivo: str):
        self.libre_desde[i] = t
        if i < ml.N_SLOTS:
            return super().cerrar_con_fill(i, t, neto, precio, motivo)
        s = self.slots[i]
        ganancia = neto - s.costo
        queda = ganancia * ml.REINV if ganancia > 0 else ganancia  # en el slot; el 10 % a holding
        base = sum(x["usdt"] for x in self.tr[i])
        quedan = []
        for x in self.tr[i]:
            x["usdt"] += queda * x["usdt"] / base
            x["ciclos"] += 1
            if x["ciclos"] >= self.max_ciclos:
                self.pend_holding += x["usdt"]
                self.st["usdt_sale_ciclos"] += x["usdt"]
                self.dias_4_ciclos.append((t - x["t0"]).total_seconds() / 86400)
            else:
                quedan.append(x)
        self.operaciones.append({"slot": i + 1, "entrada_t": s.desde, "salida_t": t, "entrada": s.entrada,
                                 "salida": precio, "qty": s.qty, "costo": s.costo, "neto": neto,
                                 "ganancia": ganancia, "motivo": motivo})
        self.st["realizado"] += ganancia
        self.st["ventas"] += 1
        self.st["ventas_grupos"] = self.st.get("ventas_grupos", 0) + 1
        if ganancia > 0:
            self.reserva += ganancia - queda
        s.abierto, s.qty, s.costo, s.armado = False, 0.0, 0.0, False
        self.atrapado[i] = False
        self.tr[i], espera = quedan, self.esp[i]
        self.esp[i] = []
        for x in espera:
            self._add(i, x)
        self._sync(i)

    def _senales(self, t_sig: pd.Timestamp, c: float, senal: bool):
        self.pendientes = []
        if not senal or self.ultimo_dia_entrada == (t_sig + pd.Timedelta(hours=1)).strftime("%Y-%m-%d"):
            return
        libres = [i for i, s in enumerate(self.slots) if not s.abierto and s.nominal >= self.cfg.min_orden]
        if libres:
            self.pendientes = [min(libres, key=lambda i: (self.libre_desde[i], i))]

    def caja(self) -> float:
        return (sum(x["usdt"] for i, s in enumerate(self.slots) if not s.abierto for x in self.tr[i])
                + sum(x["usdt"] for e in self.esp for x in e) + self.pend_holding + self.reserva
                + sum(r[0] for r in self.reserva_filtro))


class MotorCascada(MotorLotes):
    """`gc`: grupos en cascada; los atrapados esperan su TP y lo nuevo va al primer grupo libre."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.grupos: list = [[0, 1, 2]]
        self.grupo_de: dict = {0: 0, 1: 0, 2: 0}
        self.dia_grupo: dict = {}
        self.max_grupos = 1
        self.max_atrapados = 0
        self.dias_atrapado: list = []
        self.st["grupos"] = 1

    def _indices(self):
        return [i for g in self.grupos for i in g]

    def _activo(self) -> list:
        for g in self.grupos:
            if not any(self.atrapado[i] for i in g):
                return g
        base = len(self.slots)
        for k in range(3):
            self.slots.append(mm.Slot(nominal=0.0))
            self.tr.append([])
            self.esp.append([])
            self.atrapado.append(False)
            self.grupo_de[base + k] = len(self.grupos)
        self.grupos.append([base, base + 1, base + 2])
        self.st["grupos"] += 1
        self.max_grupos = max(self.max_grupos, len(self.grupos))
        return self.grupos[-1]

    def _repartir(self, g: list, tramo: dict):
        for k in g:
            MotorLotes._add(self, k, {**tramo, "usdt": tramo["usdt"] / 3})

    def _add(self, i: int, tramo: dict):
        if self.atrapado[i]:  # nada espera detrás de un atrapado: va al grupo activo
            self._repartir(self._activo(), tramo)
        else:
            super()._add(i, tramo)

    def _tercios(self, tramo: dict):
        self._repartir(self.grupos[self._g_tercios], tramo)

    def asignar(self, usdt: float, lote: int, t: pd.Timestamp, precio: float, t0: pd.Timestamp, p0: float):
        self._repartir(self._activo(), {"lote": lote, "usdt": usdt, "ciclos": 0, "t0": t0, "p0": p0})

    def cerrar_con_fill(self, i: int, t: pd.Timestamp, neto: float, precio: float, motivo: str):
        if self.atrapado[i]:
            self.dias_atrapado.append((t - self.slots[i].desde).total_seconds() / 86400)
        self._g_tercios = self.grupo_de[i]
        super().cerrar_con_fill(i, t, neto, precio, motivo)

    def marcar_atrapados(self, t_cierre: pd.Timestamp, c: float):
        nuevos = []
        for i in self._indices():
            s = self.slots[i]
            if s.abierto and not self.atrapado[i] and (
                    c <= s.entrada * (1 - self.caida) or t_cierre - s.desde >= pd.Timedelta(days=self.dias)):
                self.atrapado[i] = True
                self.st["n_atrapadas"] += 1
                nuevos.append(i)
        for i in nuevos:
            espera, self.esp[i] = self.esp[i], []
            for x in espera:
                self._add(i, x)
        self.max_atrapados = max(self.max_atrapados, sum(self.atrapado))

    def entrar_con_fill(self, i: int, t: pd.Timestamp, costo: float, qty: float, fill: float):
        super().entrar_con_fill(i, t, costo, qty, fill)
        self.dia_grupo[self.grupo_de[i]] = t.strftime("%Y-%m-%d")

    def _senales(self, t_sig: pd.Timestamp, c: float, senal: bool):
        self.pendientes = []
        if not senal:
            return
        dia = (t_sig + pd.Timedelta(hours=1)).strftime("%Y-%m-%d")
        for n, g in enumerate(self.grupos):
            if self.dia_grupo.get(n) == dia:
                continue
            libre = next((i for i in g if not self.slots[i].abierto and self.slots[i].nominal >= self.cfg.min_orden),
                         None)
            if libre is not None:
                self.pendientes.append(libre)

    def caja(self) -> float:
        return MotorGrupos.caja(self)


class MotorGruposIndep(MotorGrupos):
    """`gpi`: como `gp`, pero cada grupo tiene su propio límite de 1 compra por día."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.dia_grupo: dict = {}

    @staticmethod
    def _grupo_de(i: int) -> int:
        return -1 if i < ml.N_SLOTS else (i - ml.N_SLOTS) // 3

    def entrar_con_fill(self, i: int, t: pd.Timestamp, costo: float, qty: float, fill: float):
        super().entrar_con_fill(i, t, costo, qty, fill)
        self.dia_grupo[self._grupo_de(i)] = t.strftime("%Y-%m-%d")

    def _senales(self, t_sig: pd.Timestamp, c: float, senal: bool):
        self.pendientes = []
        if not senal:
            return
        dia = (t_sig + pd.Timedelta(hours=1)).strftime("%Y-%m-%d")
        mejor: dict = {}
        for i, s in enumerate(self.slots):
            g = self._grupo_de(i)
            if s.abierto or s.nominal < self.cfg.min_orden or self.dia_grupo.get(g) == dia:
                continue
            if g not in mejor or (self.libre_desde[i], i) < (self.libre_desde[mejor[g]], mejor[g]):
                mejor[g] = i
        self.pendientes = sorted(mejor.values())


# `gr`: el motor del real (`pkg/btc_rangos_lotes.MotorAB`), para que la simulación y el bot corran lo mismo
MotorReemplazo = ml.MotorAB


class MotorCapital(MotorLotes):
    """`gk`: capital de trabajo fijo K, sin límite de ciclos. El depósito cubre atrapados, completa
    el capital hasta K y el resto compra holding directo; la ganancia sobre K sale como ingreso en
    USDT. Ver el docstring."""

    def __init__(self, *a, capital_objetivo: float, **k):
        super().__init__(*a, **k)
        self.k = float(capital_objetivo)
        self.ingreso = 0.0
        self.max_atrapados = 0
        self.st["directo_holding"] = 0.0

    def capital_libre(self) -> float:
        return (sum(x["usdt"] for i in range(ml.N_SLOTS) if not self.atrapado[i] for x in self.tr[i])
                + sum(x["usdt"] for e in self.esp for x in e))

    def _completar(self, tramo: dict):
        if self._atrapados():
            self._add(3, tramo)
            return
        falta = [max(self.k / 3 - sum(x["usdt"] for x in self.tr[i] + self.esp[i]), 0.0) for i in range(3)]
        total = sum(falta)
        if total <= 1e-9:
            self._tercios(tramo)
            return
        for i in range(3):
            if falta[i] > 1e-9:
                self._add(i, {**tramo, "usdt": tramo["usdt"] * falta[i] / total})

    def _recortar(self):
        """El capital libre sobre K sale de los slots cerrados, primero del 4.º."""
        exceso = self.capital_libre() - self.k
        for i in (3, 0, 1, 2):
            if exceso <= 1e-9:
                return
            if self.slots[i].abierto:
                continue
            for x in self.tr[i]:
                sale = min(x["usdt"], exceso)
                x["usdt"] -= sale
                exceso -= sale
                if x["lote"] == PERM:
                    self.ingreso += sale
                else:
                    self.pend_holding += sale
                    self.st["directo_holding"] += sale
            self.tr[i] = [x for x in self.tr[i] if x["usdt"] > 1e-9]
            self._sync(i)

    def asignar(self, usdt: float, lote: int, t: pd.Timestamp, precio: float, t0: pd.Timestamp, p0: float):
        resto = usdt
        for i in self._atrapados():
            costo = self.slots[i].costo
            if resto + 1e-9 >= costo:
                self._reemplazar(i, [{"lote": lote, "usdt": costo, "ciclos": 0, "t0": t0, "p0": p0}], t, precio,
                                 "deposito")
                resto -= costo
        aporte = min(resto, max(self.k - self.capital_libre(), 0.0))
        if aporte > 1e-9:
            self._completar({"lote": lote, "usdt": aporte, "ciclos": 0, "t0": t0, "p0": p0})
        if resto - aporte > 1e-9:
            self.pend_holding += resto - aporte
            self.st["directo_holding"] += resto - aporte

    def cerrar_con_fill(self, i: int, t: pd.Timestamp, neto: float, precio: float, motivo: str):
        s = self.slots[i]
        ganancia = neto - s.costo
        if ganancia < 0:
            base = sum(x["usdt"] for x in self.tr[i])
            for x in self.tr[i]:
                x["usdt"] += ganancia * x["usdt"] / base
        self.operaciones.append({"slot": i + 1, "entrada_t": s.desde, "salida_t": t, "entrada": s.entrada,
                                 "salida": precio, "qty": s.qty, "costo": s.costo, "neto": neto,
                                 "ganancia": ganancia, "motivo": motivo})
        self.st["realizado"] += ganancia
        self.st["ventas"] += 1
        if i == 3:
            self.st["ventas_4"] += 1
        s.abierto, s.qty, s.costo, s.armado = False, 0.0, 0.0, False
        self.atrapado[i] = False
        espera, self.esp[i] = self.esp[i], []
        for x in espera:
            self._add(i, x)
        self._sync(i)
        self._recortar()
        if ganancia > 0:
            repone = min(ganancia, max(self.k - self.capital_libre(), 0.0))
            if repone > 1e-9:
                self._completar({"lote": PERM, "usdt": repone, "ciclos": 0, "t0": t, "p0": precio})
            self.ingreso += ganancia - repone

    def marcar_atrapados(self, t_cierre: pd.Timestamp, c: float):
        super().marcar_atrapados(t_cierre, c)
        self.max_atrapados = max(self.max_atrapados, sum(self.atrapado))

    def caja(self) -> float:
        return super().caja() + self.ingreso


ENTRADA, SALIDA = "E4_0.5", "S4_0.75"
MAX_CICLOS = 4  # el default del laboratorio; el real usa 3 (`ciclos_por_lote`)
PERIODOS = {
    "continuo": (pd.Timestamp("2021-01-03"), pd.Timestamp("2026-10-03")),
    "2021-2023": (pd.Timestamp("2021-01-03"), pd.Timestamp("2024-01-03")),
    "2024-2026": (pd.Timestamp("2024-01-03"), pd.Timestamp("2026-10-03")),
}
PERIODOS_D = {  # velas diarias, sólo para `dca_filtro`; la media de 100 días está lista desde nov-17
    "d_continuo": (pd.Timestamp("2017-12-03"), pd.Timestamp("2026-10-03")),
    "d_2017-2020": (pd.Timestamp("2017-12-03"), pd.Timestamp("2021-01-03")),
    "d_2021-2023": (pd.Timestamp("2021-01-03"), pd.Timestamp("2024-01-03")),
    "d_2024-2026": (pd.Timestamp("2024-01-03"), pd.Timestamp("2026-10-03")),
}
N_PLACEBO = 50


def calendario(index: pd.DatetimeIndex, desde: pd.Timestamp, hasta: pd.Timestamp, rng) -> dict:
    """{posición de la vela: [(monto, lote), …]} y la suma por ciclo, en orden."""
    deps: dict = {}
    sumas = []
    lote = 0
    inicio = desde
    while inicio < hasta:
        fin = min(inicio + pd.DateOffset(months=1), hasta)
        pos = np.flatnonzero((index >= inicio) & (index < fin))
        total = round(float(rng.uniform(100, 900)), 2)
        k = min(int(rng.integers(1, 4)), int(total // 50))
        partes = np.round(50 + (total - 50 * k) * rng.dirichlet(np.ones(k)), 2)
        partes[-1] = round(total - partes[:-1].sum(), 2)
        for p, j in zip(partes, np.sort(rng.choice(pos, size=k, replace=False))):
            deps.setdefault(int(j), []).append((float(p), lote))
            lote += 1
        sumas.append(total)
        inicio = fin
    return {"deps": deps, "sumas": sumas}


_V = _IND = _SEN = _REG = _D = _REG_D = None


def _init():
    global _V, _IND, _SEN, _REG, _D, _REG_D
    _V = pd.read_csv(REPO / "archivos/btc_rangos/velas_1h.csv", parse_dates=["date"], index_col="date")
    _IND = rr.indicadores(_V)
    _D = v04.diario_ohlc(_V)
    _IND["rango"] = rr.rango_diario(_D, _V.index)
    _SEN = rr.senal_entrada(_V, _IND, ENTRADA, False)
    # `regimen_compra` es lo que se sabe al CIERRE de cada vela; al abrir la vela vale el de la anterior
    _REG = rr.regimen_compra(v04.bt.cierre_diario(_V), _V.index).shift(1, fill_value=False)
    c = _D["close"]
    _REG_D = (c > c.rolling(rr.N_REGIMEN).mean()).shift(1, fill_value=False)  # se sabe al abrir el día


def _fin_de_ciclo(index: pd.DatetimeIndex) -> np.ndarray:
    desplazado = index - pd.Timedelta(days=2)  # el ciclo empieza el día 3, como `mm.ciclo_de`
    ciclos = np.asarray(desplazado.year * 12 + desplazado.month)
    return np.append(ciclos[1:] != ciclos[:-1], True)


def correr_lotes(sl: pd.DataFrame, sen: np.ndarray, atr_prev: np.ndarray, rango_prev: np.ndarray, deps: dict,
                 max_ciclos: float = MAX_CICLOS, atrapar: bool = True, espera_cuenta: bool = False,
                 regimen: np.ndarray | None = None, clase=MotorLotes) -> tuple[MotorLotes, list]:
    cfg = ml.config(salida=SALIDA)
    m = clase(cfg, max_ciclos=max_ciclos, atrapar=atrapar, espera_cuenta=espera_cuenta)
    o_, h_, l_, c_ = (sl[k].to_numpy() for k in ("open", "high", "low", "close"))
    fin = _fin_de_ciclo(sl.index)
    fotos = []
    m.netos = []  # neto acumulado (realizado − atrapadas − latente) en cada corte del día 3
    hora = pd.Timedelta(hours=1)
    for j, t in enumerate(sl.index):
        c = float(c_[j])
        m.vela(t, float(o_[j]), h_[j], l_[j], c, bool(sen[j]), float(atr_prev[j]), float(rango_prev[j]),
               deps.get(j, ()), compra=regimen is None or bool(regimen[j]))
        caja = m.caja() - getattr(m, "ingreso", 0.0)  # la caja de ingreso de `gk` no opera ni espera
        m.st["ocioso"] += caja
        m.st["total"] += caja + m.invertido()
        if fin[j]:
            fotos.append((t + hora, m.valor_btc(c), m.bench_btc, c))
            m.netos.append(m.st["realizado"] - m.st["atrapadas_costo"] - m.latente(c))
    return m, fotos


def dca_filtro(v: pd.DataFrame, regimen: np.ndarray, deps: dict, paso: pd.Timedelta) -> dict:
    """Cada depósito compra BTC a la apertura de la primera vela en COMPRA desde que llega (la suya
    si ya está en COMPRA). El DCA puro lo compra en su vela. Mismos costos y redondeo."""
    o_, c_ = v["open"].to_numpy(), v["close"].to_numpy()
    n = len(v)
    siguiente = np.full(n + 1, n)
    for j in range(n - 1, -1, -1):
        siguiente[j] = j if regimen[j] else siguiente[j + 1]
    filas = []  # (llega, compra o n, usdt, btc, btc_dca)
    for j, lst in deps.items():
        k = siguiente[j]
        for monto, _ in lst:
            btc = mm._redondear(monto * (1 - mm.COMISION) / (float(o_[k]) * (1 + mm.SLIPPAGE))) if k < n else 0.0
            dca = mm._redondear(monto * (1 - mm.COMISION) / (float(o_[j]) * (1 + mm.SLIPPAGE)))
            filas.append((j, k, monto, btc, dca))
    f = np.array(filas)
    fotos = []
    for e in np.flatnonzero(_fin_de_ciclo(v.index)):
        llego, compro = f[:, 0] <= e, f[:, 1] <= e
        espera = llego & ~compro
        fotos.append((v.index[e] + paso, f[compro, 3].sum() + f[espera, 2].sum() / c_[e], f[llego, 4].sum(), c_[e]))
    espera_fin = f[:, 1] >= n
    ocioso = (np.minimum(f[:, 1], n) - f[:, 0]).sum() / (n - f[:, 0]).sum() * 100  # USDT × vela esperando
    return {"bot_btc": f[:, 3].sum() + f[espera_fin, 2].sum() / c_[-1], "bench_btc": f[:, 4].sum(),
            "fotos": fotos, "ocioso_pct": ocioso, "usdt_espera_fin": f[espera_fin, 2].sum()}


def _desplazar(reg: pd.Series, semilla: int, por_dia: int) -> pd.Series:
    """Placebo del filtro: la misma serie de ventanas desplazada en el tiempo un número de días al azar."""
    dias = len(reg) // por_dia
    k = int(np.random.default_rng(20_000 + semilla).integers(60, dias - 60)) * por_dia
    return pd.Series(np.roll(reg.to_numpy(), k), index=reg.index)


def correr(args) -> dict:
    periodo, semilla, modo = args
    diario = periodo.startswith("d_")
    desde, hasta = (PERIODOS_D if diario else PERIODOS)[periodo]
    v = _D if diario else _V
    sl = v.loc[(v.index >= desde) & (v.index < hasta)]
    semilla_cal = [semilla, 10 + list(PERIODOS_D).index(periodo)] if diario else [semilla, list(PERIODOS).index(periodo)]
    cal = calendario(sl.index, desde, hasta, np.random.default_rng(semilla_cal))
    out = {"periodo": periodo, "semilla": semilla, "modo": modo, "depositado": sum(cal["sumas"])}
    reg = _REG_D if diario else _REG
    if modo.startswith("placebo_r_"):
        reg = _desplazar(reg, semilla, 1 if diario else 24)
    reg_a = reg.reindex(sl.index).fillna(False).to_numpy(dtype=bool)
    if modo.endswith("dca_filtro"):
        r = dca_filtro(sl, reg_a, cal["deps"], pd.Timedelta(days=1) if diario else pd.Timedelta(hours=1))
        out.update({k: r[k] for k in ("bot_btc", "bench_btc", "ocioso_pct", "usdt_espera_fin")})
        out["ventaja_pct"] = (out["bot_btc"] / out["bench_btc"] - 1) * 100
        if periodo in ("continuo", "d_continuo") and not modo.startswith("placebo"):
            out["fotos"] = r["fotos"]
        return out
    sen = _SEN
    if modo.startswith(("placebo_b", "placebo_gp", "placebo_gc", "placebo_gr", "placebo_gk")):
        p = _SEN.loc[sl.index].mean()
        sen = pd.Series(np.random.default_rng(10_000 + semilla).random(len(_V)) < p, index=_V.index)
    sen_a = sen.reindex(sl.index).fillna(False).to_numpy()
    atr_prev = _IND["atr"].shift(1).reindex(sl.index).to_numpy()
    rango_prev = _IND["rango"].shift(1).reindex(sl.index).to_numpy()
    p_fin = float(sl["close"].iloc[-1])
    if modo == "actual":
        sumas = cal["sumas"]
        cfg = mm.Config(slots="A", salida=SALIDA, ganancia="G4", capital=sumas[0], reposicion_parcial=True)
        r = mm.simular(_V, sen, _IND["atr"], cfg, lambda k: sumas[k] if k < len(sumas) else 0.0, desde, hasta,
                       rango=_IND["rango"])
        me = pd.DataFrame(r.motor.meses)
        # el benchmark es el mismo DCA puro de los depósitos al azar, no el del día 3
        o_ = sl["open"].to_numpy()
        bench = sum(mm._redondear(monto * (1 - mm.COMISION) / (float(o_[j]) * (1 + mm.SLIPPAGE)))
                    for j, lst in cal["deps"].items() for monto, _ in lst)
        out.update({"bot_btc": r.patrimonio_btc, "bench_btc": bench, "holding_btc": r.motor.holding_btc,
                    "realizado": float(me["realizado"].sum()), "atrapadas_costo": float(me["atrapadas_costo"].sum()),
                    "latente_fin": 0.0, "n_atrapadas": int(me["n_atrapadas"].sum()),
                    "operaciones": len(r.motor.operaciones)})
        out["ventaja_pct"] = (out["bot_btc"] / out["bench_btc"] - 1) * 100
        return out
    filtro = "fb" in modo
    m, fotos = correr_lotes(sl, sen_a, atr_prev, rango_prev, cal["deps"],
                            max_ciclos=np.inf if modo.endswith("inf") or "gk" in modo else int(modo[-1]),
                            espera_cuenta=True, regimen=reg_a if filtro else None,
                            clase=(partial(MotorCapital, capital_objetivo=float(modo.split("gk")[1])) if "gk" in modo
                                   else MotorReemplazo if "gr" in modo else MotorCascada if "gc" in modo
                                   else MotorGruposIndep if "gpi" in modo
                                   else MotorGrupos if "gp" in modo else MotorLotes))
    err = m.conservacion()
    if abs(err) > 1e-6 * max(m.st["depositado"], 1.0):
        raise AssertionError(f"conservación rota en {periodo}/{semilla}/{modo}: {err}")
    st = m.st
    latente = sum(s.costo - s.qty * p_fin for s in m.slots if s.abierto)
    out.update({"bot_btc": m.valor_btc(p_fin), "bench_btc": m.bench_btc, "holding_btc": m.holding_btc,
                "realizado": st["realizado"], "atrapadas_costo": st["atrapadas_costo"], "latente_fin": latente,
                "n_atrapadas": st["n_atrapadas"], "reemplazos_deposito": st["reemplazos_deposito"],
                "reemplazos_4": st["reemplazos_4"], "ventas_4": st["ventas_4"], "operaciones": len(m.operaciones),
                "usdt_sale_ciclos": st["usdt_sale_ciclos"], "usdt_sale_atrapado": st["usdt_sale_atrapado"],
                "dias_4_ciclos_mediana": float(np.median(m.dias_4_ciclos)) if m.dias_4_ciclos else np.nan,
                "ocioso_pct": st["ocioso"] / st["total"] * 100 if st["total"] else np.nan,
                "atr_usdt": st["atr_usdt"],
                "atr_vs_dep_pct": (st["atr_btc_bot"] / st["atr_btc_dca"] - 1) * 100 if st["atr_btc_dca"] else np.nan,
                "atrapados_fin": sum(m.atrapado), "caja_fin": m.caja(),
                "grupos": st.get("grupos", 0), "max_grupos": getattr(m, "max_grupos", 0),
                "ventas_grupos": st.get("ventas_grupos", 0), "max_atrapados": getattr(m, "max_atrapados", 0),
                "dias_atrapado_mediana": float(np.median(m.dias_atrapado)) if getattr(m, "dias_atrapado", None)
                else np.nan,
                "dias_atrapado_max": max(m.dias_atrapado) if getattr(m, "dias_atrapado", None) else np.nan,
                **{k: st.get(k, 0) for k in ("reemplazos_grupo", "reemplazos_grupo_barato", "grupo_a_holding")},
                "neto": st["realizado"] - st["atrapadas_costo"] - latente, "capital_medio": st["total"] / len(sl),
                "riqueza_vs_dca": (m.valor_btc(p_fin) - m.bench_btc) * p_fin,
                "ingreso_pagado": getattr(m, "ingreso", 0.0), "directo_holding": st.get("directo_holding", 0.0)})
    out["ventaja_pct"] = (out["bot_btc"] / out["bench_btc"] - 1) * 100
    if periodo == "continuo" and not modo.startswith("placebo"):
        out["fotos"] = fotos
        out["netos"] = m.netos
    return out


# --- neto mes a mes con el corte del real ---------------------------------------------
def mensual_lotes(args) -> list:
    """Los cortes del día 3 de `MotorLotes.corte_mensual` (los mismos que escribe el real) en el
    continuo, para un calendario. El % del ciclo es sobre el capital del bot al empezarlo."""
    semilla, max_ciclos = args
    desde, hasta = PERIODOS["continuo"]
    sl = _V.loc[(_V.index >= desde) & (_V.index < hasta)]
    cal = calendario(sl.index, desde, hasta, np.random.default_rng([semilla, 0]))
    sen = _SEN.reindex(sl.index).fillna(False).to_numpy()
    atr_prev = _IND["atr"].shift(1).reindex(sl.index).to_numpy()
    rango_prev = _IND["rango"].shift(1).reindex(sl.index).to_numpy()
    m = MotorLotes(ml.config(salida=SALIDA), max_ciclos=max_ciclos, espera_cuenta=True)
    o_, h_, l_, c_ = (sl[k].to_numpy() for k in ("open", "high", "low", "close"))
    m.iniciar_cortes(0.0, float(o_[0]))
    for j, t in enumerate(sl.index):
        ciclo = mm.ciclo_de(t, 3)
        if m.ciclo is not None and ciclo != m.ciclo:
            m.corte_mensual(t, float(o_[j]))
        m.ciclo = ciclo
        m.vela(t, float(o_[j]), h_[j], l_[j], float(c_[j]), bool(sen[j]), float(atr_prev[j]), float(rango_prev[j]),
               cal["deps"].get(j, ()))
    return [{**f, "semilla": semilla} for f in m.meses]


def informe_mensual(max_ciclos: int, procesos: int, semillas: int = 50) -> None:
    with Pool(procesos, initializer=_init) as pool:
        filas = [f for lst in pool.map(mensual_lotes, [(k, max_ciclos) for k in range(semillas)]) for f in lst]
    d = pd.DataFrame(filas)
    d = d[d["capital_inicio"] > 0].copy()  # el primer ciclo arranca sin capital
    d["neto_pct"] = d["neto"] / d["capital_inicio"] * 100
    d["var_btc"] = (d["precio_cierre"] / d["precio_inicio"] - 1) * 100
    f = OUT / f"b{max_ciclos}_mensual_cortes.csv"
    d.to_csv(f, index=False)
    print(f"{len(d)} ciclos ({semillas} calendarios) → {f}")
    print(f"Neto del ciclo según cuánto se movió BTC (lotes de {max_ciclos} ciclos, corte del día 3):")
    for nombre, g in (("cae más de 5 %", d[d.var_btc < -5]), ("entre −5 % y +5 %", d[d.var_btc.between(-5, 5)]),
                      ("sube más de 5 %", d[d.var_btc > 5])):
        print(f"  {nombre:18} neto mediano {g.neto_pct.median():+6.2f} % · ciclos con neto ≥ 0: "
              f"{(g.neto_pct >= 0).mean():.0%} de {len(g)}")
    print(f"  todos              neto medio {d.neto_pct.mean():+.2f} % · mediano {d.neto_pct.median():+.2f} % · "
          f"correlación con BTC {d[['neto_pct', 'var_btc']].corr().iloc[0, 1]:.2f}")


# --- pruebas ------------------------------------------------------------------------
def _velas_sinteticas(n_dias: int, tocar_tp: bool = True) -> pd.DataFrame:
    """Precio plano en 100; cada día, la vela de las 12:00 sube el high a 102 (toca el TP)."""
    idx = pd.date_range("2025-01-03", periods=n_dias * 24, freq="h")
    v = pd.DataFrame({"open": 100.0, "high": 100.0, "low": 100.0, "close": 100.0}, index=idx)
    if tocar_tp:
        v.loc[v.index.hour == 12, "high"] = 102.0
    return v


def prueba() -> None:
    com, slip = mm.COMISION, mm.SLIPPAGE
    # 1) caso a mano: 1 depósito de 300, señal a las 00:00 de cada día, R = 2 % → TP = +1,5 %
    v = _velas_sinteticas(6)
    sen = (v.index.hour == 0)
    rango = np.full(len(v), 0.02)
    m, _ = correr_lotes(v, sen, np.full(len(v), np.nan), rango, {0: [(300.0, 0)]})
    assert [op["slot"] for op in m.operaciones] == [1, 1, 1, 1, 2, 2], m.operaciones
    fill = 100 * (1 + slip)
    q1 = mm._redondear(100 * (1 - com) / fill)
    tp = fill * 1.015
    g1 = q1 * tp * (1 - slip) * (1 - com) - 100
    assert abs(m.operaciones[0]["ganancia"] - g1) < 1e-9, (m.operaciones[0]["ganancia"], g1)
    # tras el 4.º ciclo el tramo del lote (100 USDT) se compra en holding a la apertura siguiente
    q_hold = mm._redondear((100 + 0.1 * sum(op["ganancia"] for op in m.operaciones[:4])) * (1 - com) / fill)
    assert m.st["usdt_sale_ciclos"] == 100.0, m.st
    assert abs(m.holding_btc - q_hold) < 1e-12, (m.holding_btc, q_hold)
    assert abs(m.conservacion()) < 1e-9
    print(f"✔ caso a mano: 4 ciclos → 100 USDT del lote a holding ({m.holding_btc:.6f} BTC)")

    # 2) atrapado y reemplazo: sin TP, cae −12 %; el depósito siguiente cubre y lo reemplaza
    v = _velas_sinteticas(3, tocar_tp=False)
    v.iloc[30:, :] = 88.0
    sen = np.zeros(len(v), bool)
    sen[0] = True
    m, _ = correr_lotes(v, sen, np.full(len(v), np.nan), np.full(len(v), 0.02), {0: [(300.0, 0)], 40: [(50.0, 1)],
                                                                                    50: [(60.0, 2)]})
    assert m.st["n_atrapadas"] == 1 and m.st["reemplazos_deposito"] == 0, m.st
    assert m.st["reemplazos_4"] == 1, "50 no cubre 100; el 4.º slot con 50 + 60 = 110 sí"
    assert abs(m.holding_btc - mm._redondear(100 * (1 - com) / fill)) < 1e-12
    assert abs(m.st["atr_btc_bot"] / m.st["atr_btc_dca"] - 1) < 1e-4, "1.ª compra el día del depósito ≈ DCA"
    assert abs(m.conservacion()) < 1e-9
    print("✔ atrapado: 50 va al 4.º slot, con 60 más llega a 110 y reemplaza al de 100")

    # 3) filtro: depósito en VENTA espera sin operar, el DCA compra ese día, entra en la 1.ª vela de COMPRA
    v = _velas_sinteticas(4, tocar_tp=False)
    v.iloc[48, v.columns.get_loc("open")] = 105.0
    reg = np.arange(len(v)) >= 48
    sen = np.zeros(len(v), bool)
    sin_atr, rg = np.full(len(v), np.nan), np.full(len(v), 0.02)
    m, _ = correr_lotes(v.iloc[:48], sen[:48], sin_atr[:48], rg[:48], {5: [(300.0, 0)]}, regimen=reg[:48])
    assert [r[0] for r in m.reserva_filtro] == [300.0] and all(s.nominal == 0 for s in m.slots)
    assert m.bench_btc == mm._redondear(300 * (1 - com) / (100 * (1 + slip)))
    assert abs(m.conservacion()) < 1e-9 and abs(m.valor_btc(100.0) - 3.0) < 1e-12
    m, _ = correr_lotes(v.iloc[:49], sen[:49], sin_atr[:49], rg[:49], {5: [(300.0, 0)]}, regimen=reg[:49])
    assert not m.reserva_filtro and [round(s.nominal, 9) for s in m.slots[:3]] == [100.0] * 3
    assert all(x["t0"] == v.index[5] and x["p0"] == 100.0 for k in range(3) for x in m.tr[k])
    r = dca_filtro(v, reg, {5: [(300.0, 0)]}, pd.Timedelta(hours=1))
    assert r["bot_btc"] == mm._redondear(300 * (1 - com) / (105 * (1 + slip))), r
    print("✔ filtro: el depósito en VENTA espera y entra en la 1.ª vela de COMPRA; dca_filtro compra ahí a 105")

    # 4) contraste: sin límite de ciclos ni atrapados, un depósito inicial = Motor v0.3 con G4
    _init()
    desde, hasta = PERIODOS["2024-2026"]
    sl = _V.loc[(_V.index >= desde) & (_V.index < hasta)]
    sen_a = _SEN.reindex(sl.index).fillna(False).to_numpy()
    atr_prev = _IND["atr"].shift(1).reindex(sl.index).to_numpy()
    rango_prev = _IND["rango"].shift(1).reindex(sl.index).to_numpy()
    m, _ = correr_lotes(sl, sen_a, atr_prev, rango_prev, {0: [(600.0, 0)]}, max_ciclos=np.inf, atrapar=False)
    cfg = mm.Config(slots="A", salida=SALIDA, ganancia="G4", capital=600.0, cierre_forzado=False)
    r = mm.simular(_V, _SEN, _IND["atr"], cfg, lambda k: 0.0, desde, hasta, rango=_IND["rango"])
    a = pd.DataFrame(m.operaciones)[["slot", "entrada_t", "salida_t", "ganancia"]]
    b = pd.DataFrame(r.motor.operaciones)[["slot", "entrada_t", "salida_t", "ganancia"]]
    assert len(a) == len(b), (len(a), len(b))
    assert (a[["slot", "entrada_t", "salida_t"]].values == b[["slot", "entrada_t", "salida_t"]].values).all()
    assert np.allclose(a["ganancia"], b["ganancia"], atol=1e-9)
    print(f"✔ contraste con el motor actual (v0.3 + G4): {len(a)} operaciones idénticas")

    # 5) el filtro siempre en COMPRA da exactamente lo mismo que sin filtro
    cal = calendario(sl.index, desde, hasta, np.random.default_rng([0, 2]))
    m1, _ = correr_lotes(sl, sen_a, atr_prev, rango_prev, cal["deps"], espera_cuenta=True)
    m2, _ = correr_lotes(sl, sen_a, atr_prev, rango_prev, cal["deps"], espera_cuenta=True,
                         regimen=np.ones(len(sl), bool))
    p = float(sl["close"].iloc[-1])
    assert m1.valor_btc(p) == m2.valor_btc(p) and len(m1.operaciones) == len(m2.operaciones)
    print(f"✔ fb4 con régimen siempre COMPRA = b4 ({len(m1.operaciones)} operaciones)")

    # 6) grupo paralelo: 300 llenan A en 3 días sin TP; 150 llegan con A abierto y abren 3 slots
    #    de 50; desde el día 7 se toca el TP cada día; los 3 últimos días sin señal, para cerrar todo
    v = _velas_sinteticas(40, tocar_tp=False)
    v.loc[(v.index.hour == 12) & (v.index >= v.index[0] + pd.Timedelta(days=7)), "high"] = 102.0
    sen = (v.index.hour == 0) & (v.index < v.index[-1] - pd.Timedelta(days=3))
    sin_atr, rg = np.full(len(v), np.nan), np.full(len(v), 0.02)
    m, _ = correr_lotes(v, sen, sin_atr, rg, {0: [(300.0, 0)], 80: [(150.0, 1)]}, max_ciclos=3, espera_cuenta=True,
                        clase=MotorGrupos)
    assert m.grupos == [[4, 5, 6]] and m.st["grupos"] == 1 and m.max_grupos == 1, (m.grupos, m.st)
    ops = pd.DataFrame(m.operaciones)
    assert list(ops["slot"].iloc[:6]) == [1, 2, 3, 5, 6, 7], ops["slot"].tolist()  # 5-7 = índices 4-6
    assert (ops["slot"] >= 5).sum() == 9 == m.st["ventas_grupos"], "3 ciclos por cada slot del grupo"
    assert not any(s.abierto for s in m.slots) and not any(m.tr[i] or m.esp[i] for i in (4, 5, 6))
    gan_b = ops.loc[ops["slot"] >= 5, "ganancia"].sum()
    gan_a = ops.loc[ops["slot"] <= 3, "ganancia"].sum()
    assert abs(m.st["usdt_sale_ciclos"] - (300 + 150 + 0.9 * gan_b)) < 1e-9, "B pasa a holding con su 90 %"
    perm_a = sum(x["usdt"] for i in range(3) for x in m.tr[i] if x["lote"] == PERM)
    assert abs(perm_a - 0.9 * gan_a) < 1e-9, "la ganancia de A sigue en A; la de B no entra"
    assert abs(m.conservacion()) < 1e-9
    print(f"✔ grupo paralelo: 150 con A abierto abren 3 slots, hacen 9 ventas y pasan a holding con su 90 % "
          f"({gan_b:.2f} USDT de ganancia)")

    # 7) con A atrapado entero, el depósito reemplaza primero; el resto va a A, que quedó libre
    v = _velas_sinteticas(6, tocar_tp=False)
    v.iloc[75:, :] = 88.0
    sen = (v.index.hour == 0) & (v.index < v.index[0] + pd.Timedelta(days=3))
    m, _ = correr_lotes(v, sen, sin_atr[:len(v)], rg[:len(v)], {0: [(300.0, 0)], 90: [(400.0, 1)]}, max_ciclos=3,
                        espera_cuenta=True, clase=MotorGrupos)
    assert m.st["reemplazos_deposito"] == 3 and not m.grupos, (m.st, m.grupos)
    assert abs(m.holding_btc - 3 * mm._redondear(100 * (1 - com) / fill)) < 1e-12
    assert abs(m.conservacion()) < 1e-9
    print("✔ grupos con A atrapado: 400 reemplazan a los 3 (300) y los 100 restantes van en tercios a A")

    # 8) límite por grupo: A1 abre el día 0; 150 llegan con A1 abierto; el día 1 compran A2 y B1 a la vez
    v = _velas_sinteticas(4, tocar_tp=False)
    sen = (v.index.hour == 0)
    for clase, abiertos in ((MotorGrupos, [0, 1]), (MotorGruposIndep, [0, 1, 4])):
        m, _ = correr_lotes(v.iloc[:26], sen[:26], sin_atr[:26], rg[:26], {0: [(300.0, 0)], 5: [(150.0, 1)]},
                            max_ciclos=3, espera_cuenta=True, clase=clase)
        assert [i for i, s in enumerate(m.slots) if s.abierto] == abiertos, (clase.__name__, m.slots)
        assert abs(m.conservacion()) < 1e-9
    print("✔ gpi: cada grupo tiene su compra diaria (el día 1 entran A2 y B1; con gp sólo A2)")

    # 9) cascada: A abre en 3 días a 100; 90 llegan con A abierto y esperan en tercios; cae a 88 y A se
    #    atrapa: los 90 se mudan a B; 150 más van a B (no reemplazan); B compra 1 por día; vuelve a
    #    100 con el TP tocado: A y B venden; 60 nuevos vuelven a A
    v = _velas_sinteticas(12, tocar_tp=False)
    v.iloc[75:150, :] = 88.0
    v.iloc[160, v.columns.get_loc("high")] = 102.0
    sen = (v.index.hour == 0)
    sin_atr, rg = np.full(len(v), np.nan), np.full(len(v), 0.02)
    deps = {0: [(300.0, 0)], 60: [(90.0, 1)], 90: [(150.0, 2)], 170: [(60.0, 3)]}
    m, _ = correr_lotes(v.iloc[:96], sen[:96], sin_atr[:96], rg[:96], deps, max_ciclos=3, espera_cuenta=True,
                        clase=MotorCascada)
    assert m.grupos == [[0, 1, 2], [4, 5, 6]] and all(m.atrapado[:3]) and m.holding_btc == 0, (m.grupos, m.atrapado)
    assert not any(m.esp[i] for i in range(3))
    assert [round(sum(x["usdt"] for x in m.tr[i]), 9) for i in (4, 5, 6)] == [80.0] * 3, m.tr[4:]
    m, _ = correr_lotes(v.iloc[:150], sen[:150], sin_atr[:150], rg[:150], deps, max_ciclos=3, espera_cuenta=True,
                        clase=MotorCascada)
    abiertos = [s.desde.day for s in m.slots[4:7]]
    assert all(m.slots[i].abierto for i in (4, 5, 6)) and len(set(abiertos)) == 3, abiertos
    m, _ = correr_lotes(v, sen, sin_atr, rg, deps, max_ciclos=3, espera_cuenta=True, clase=MotorCascada)
    ops = pd.DataFrame(m.operaciones)
    assert set(ops["slot"].iloc[:6]) == {1, 2, 3, 5, 6, 7} and m.st["reemplazos_deposito"] == 0, ops
    assert any(x["lote"] == 3 for i in range(3) for x in m.tr[i] + m.esp[i]), "el depósito vuelve a A"
    assert not any(x["lote"] == 3 for i in (4, 5, 6) for x in m.tr[i] + m.esp[i])
    assert len(m.grupos) == 2 and abs(m.conservacion()) < 1e-9
    print("✔ cascada: A atrapado → lo que esperaba y lo nuevo van a B, sin reemplazos; A se destraba y recibe lo nuevo")

    # 10) gr: A abierto sin atrapar → 450 abren B (150 por slot, sin señal no compra); A cae −12 % y
    #     se atrapa; cada slot libre de B cubre a uno de A: BTC de A a holding, los tramos se mudan
    q100 = mm._redondear(100 * (1 - com) / fill)
    v = _velas_sinteticas(8, tocar_tp=False)
    v.iloc[100:, :] = 88.0
    sen = (v.index.hour == 0) & (v.index < v.index[0] + pd.Timedelta(days=3))
    deps = {0: [(300.0, 0)], 80: [(450.0, 1)]}
    m, _ = correr_lotes(v.iloc[:100], sen[:100], sin_atr[:100], rg[:100], deps, max_ciclos=3, espera_cuenta=True,
                        clase=MotorReemplazo)
    assert m.st["grupos"] == 1 and [round(sum(x["usdt"] for x in m.tr[i]), 9) for i in (4, 5, 6)] == [150.0] * 3
    m, _ = correr_lotes(v, sen, sin_atr[:len(v)], rg[:len(v)], deps, max_ciclos=3, espera_cuenta=True,
                        clase=MotorReemplazo)
    assert m.st["reemplazos_grupo"] == 3 and not any(m.atrapado) and abs(m.holding_btc - 3 * q100) < 1e-12, m.st
    assert not any(m.tr[i] for i in (4, 5, 6)) and all(m.tr[i][0]["lote"] == 1 for i in range(3)), m.tr
    assert abs(m.conservacion()) < 1e-9
    print("✔ gr: con A abierto, 450 abren B; A se atrapa y B lo cubre (3 reemplazos, BTC de A a holding)")

    # 11) gr: B hace sus 3 ciclos; su capital va a holding y su ganancia a A
    v = _velas_sinteticas(40, tocar_tp=False)
    v.loc[(v.index.hour == 12) & (v.index >= v.index[0] + pd.Timedelta(days=7)), "high"] = 102.0
    sen = (v.index.hour == 0) & (v.index < v.index[-1] - pd.Timedelta(days=3))
    m, _ = correr_lotes(v, sen, np.full(len(v), np.nan), np.full(len(v), 0.02), {0: [(300.0, 0)], 80: [(150.0, 1)]},
                        max_ciclos=3, espera_cuenta=True, clase=MotorReemplazo)
    ops = pd.DataFrame(m.operaciones)
    assert (ops["slot"] >= 5).sum() == 9 and not any(m.tr[i] or m.esp[i] for i in (4, 5, 6)), ops["slot"].tolist()
    assert abs(m.st["usdt_sale_ciclos"] - 450.0) < 1e-9, "a holding va sólo el capital de los lotes"
    perm_a = sum(x["usdt"] for i in range(4) for x in m.tr[i] + m.esp[i] if x["lote"] == PERM)
    assert abs(perm_a - 0.9 * ops["ganancia"].sum()) < 1e-9, "toda la ganancia reinvertida termina en A"
    assert abs(m.conservacion()) < 1e-9
    print(f"✔ gr: B vende 9 veces, su capital (150) va a holding y su ganancia a A ({perm_a:.2f} USDT en A)")
    m, _ = correr_lotes(v, sen, np.full(len(v), np.nan), np.full(len(v), 0.02), {0: [(300.0, 0)], 80: [(150.0, 1)]},
                        max_ciclos=np.inf, espera_cuenta=True, clase=MotorReemplazo)
    ops = pd.DataFrame(m.operaciones)
    en_b = sum(x["usdt"] for i in (4, 5, 6) for x in m.tr[i])
    gan_b = ops.loc[ops["slot"] >= 5, "ganancia"].sum()
    assert m.st["usdt_sale_ciclos"] == 0 and abs(en_b - (150 + 0.9 * gan_b)) < 1e-9, (m.st, en_b)
    assert abs(m.conservacion()) < 1e-9
    print(f"✔ grinf: sin límite de ciclos nada sale a holding por ciclos; B crece con su 90 % ({en_b:.2f} USDT)")

    # 12) gr: A y B atrapados y 20 no cubren a nadie → el grupo más barato (B, 90 contra 300) a holding
    v = _velas_sinteticas(10, tocar_tp=False)
    v.iloc[170:, :] = 88.0
    sen = (v.index.hour == 0) & (v.index < v.index[0] + pd.Timedelta(days=7))
    m, _ = correr_lotes(v, sen, sin_atr[:len(v)], rg[:len(v)], {0: [(300.0, 0)], 80: [(90.0, 1)], 180: [(20.0, 2)]},
                        max_ciclos=3, espera_cuenta=True, clase=MotorReemplazo)
    q30 = mm._redondear(30 * (1 - com) / fill)
    assert m.st["grupo_a_holding"] == 1 and m.st["reemplazos_grupo_barato"] == 3, m.st
    assert all(m.atrapado[:3]) and not any(m.atrapado[4:7]) and abs(m.holding_btc - 3 * q30) < 1e-12
    assert [round(sum(x["usdt"] for x in m.tr[i]), 9) for i in (4, 5, 6)] == [round(20 / 3, 9)] * 3
    assert abs(m.conservacion()) < 1e-9
    print("✔ gr: A y B atrapados y el depósito no cubre → B (el más barato) pasa a holding y recibe los 20")

    # 13) gr: A atrapado sin B; 50 no cubren → 4.º slot; con 60 más (110) reemplaza a uno de A
    v = _velas_sinteticas(8, tocar_tp=False)
    v.iloc[100:, :] = 88.0
    sen = (v.index.hour == 0) & (v.index < v.index[0] + pd.Timedelta(days=3))
    m, _ = correr_lotes(v, sen, sin_atr[:len(v)], rg[:len(v)], {0: [(300.0, 0)], 120: [(50.0, 1)], 130: [(60.0, 2)]},
                        max_ciclos=3, espera_cuenta=True, clase=MotorReemplazo)
    assert m.st["reemplazos_4"] == 1 and sum(m.atrapado) == 2 and m.st["grupos"] == 0, m.st
    assert abs(m.holding_btc - q100) < 1e-12 and abs(m.conservacion()) < 1e-9
    print("✔ gr: sin B, el depósito que no cubre va al 4.º slot y con el siguiente reemplaza al atrapado")

    # 14) gk: K = 300; de 450, 300 llenan los slots y 150 compran holding directo; el capital no
    #     crece: toda la ganancia sale a la caja de ingreso
    gk300 = partial(MotorCapital, capital_objetivo=300.0)
    v = _velas_sinteticas(6)
    m, _ = correr_lotes(v, v.index.hour == 0, np.full(len(v), np.nan), np.full(len(v), 0.02), {0: [(450.0, 0)]},
                        max_ciclos=np.inf, espera_cuenta=True, clase=gk300)
    gan = sum(op["ganancia"] for op in m.operaciones)
    assert len(m.operaciones) == 6 and abs(m.ingreso - gan) < 1e-9 and m.reserva == 0, (len(m.operaciones), m.ingreso)
    assert abs(m.capital_libre() - 300.0) < 1e-9 and m.st["directo_holding"] == 150.0, m.st
    assert abs(m.holding_btc - mm._redondear(150 * (1 - com) / fill)) < 1e-12 and abs(m.conservacion()) < 1e-9
    print(f"✔ gk: 300 operan, 150 van directo a holding y la ganancia ({gan:.2f} USDT) sale como ingreso")

    # 15) gk: los 3 atrapados; 250 cubren a 2 y los 50 que faltan para K van al 4.º slot; con 450
    #     cubren a los 3 y los 150 restantes compran holding directo
    v = _velas_sinteticas(6, tocar_tp=False)
    v.iloc[75:, :] = 88.0
    sen = (v.index.hour == 0) & (v.index < v.index[0] + pd.Timedelta(days=3))
    sin_atr, rg = np.full(len(v), np.nan), np.full(len(v), 0.02)
    m, _ = correr_lotes(v, sen, sin_atr, rg, {0: [(300.0, 0)], 90: [(250.0, 1)]}, max_ciclos=np.inf,
                        espera_cuenta=True, clase=gk300)
    assert m.st["reemplazos_deposito"] == 2 and sum(m.atrapado) == 1 and m.st["directo_holding"] == 0, m.st
    assert abs(sum(x["usdt"] for x in m.tr[3]) - 50.0) < 1e-9 and abs(m.holding_btc - 2 * q100) < 1e-12
    assert abs(m.conservacion()) < 1e-9
    m, _ = correr_lotes(v, sen, sin_atr, rg, {0: [(300.0, 0)], 90: [(450.0, 1)]}, max_ciclos=np.inf,
                        espera_cuenta=True, clase=gk300)
    q150 = mm._redondear(150 * (1 - com) / (88 * (1 + slip)))
    assert m.st["reemplazos_deposito"] == 3 and m.st["directo_holding"] == 150.0 and not m.tr[3], m.st
    assert abs(m.holding_btc - (3 * q100 + q150)) < 1e-12 and abs(m.conservacion()) < 1e-9
    print("✔ gk: el depósito cubre atrapados, completa hasta K por el 4.º slot y el resto va directo a holding")

    # 16) gk: los 3 atrapados y 50 en el 4.º slot; el precio vuelve y los 3 venden solos a su TP: el
    #     capital vuelve a K, los 50 del depósito compran holding y toda la ganancia es ingreso
    v = _velas_sinteticas(10, tocar_tp=False)
    v.iloc[75:150, :] = 88.0
    v.iloc[160, v.columns.get_loc("high")] = 102.0
    sen = (v.index.hour == 0) & (v.index < v.index[0] + pd.Timedelta(days=3))
    m, _ = correr_lotes(v, sen, np.full(len(v), np.nan), np.full(len(v), 0.02), {0: [(300.0, 0)], 90: [(50.0, 1)]},
                        max_ciclos=np.inf, espera_cuenta=True, clase=gk300)
    gan = sum(op["ganancia"] for op in m.operaciones)
    assert len(m.operaciones) == 3 and m.st["reemplazos_deposito"] == 0 and not any(m.atrapado), m.st
    assert abs(m.capital_libre() - 300.0) < 1e-9 and abs(m.st["directo_holding"] - 50.0) < 1e-9, m.st
    assert abs(m.ingreso - gan) < 1e-9 and not m.tr[3] and abs(m.conservacion()) < 1e-9, (m.ingreso, gan)
    print("✔ gk: los atrapados venden solos → el capital vuelve a K, el depósito sobrante va a holding")


# --- informe ------------------------------------------------------------------------
VARIANTES = {"actual": None, "b1": "placebo_b1", "b2": "placebo_b2", "b3": "placebo_b3", "b4": "placebo_b4",
             "fb1": "placebo_r_fb1", "fb2": "placebo_r_fb2", "fb4": "placebo_r_fb4",
             "dca_filtro": "placebo_r_dca_filtro", "gp3": "placebo_gp3", "gpi3": "placebo_gpi3", "gc3": "placebo_gc3",
             "gr3": "placebo_gr3", "grinf": "placebo_grinf", "binf": "placebo_binf",
             "gk300": "placebo_gk300", "gk600": "placebo_gk600", "gk1200": "placebo_gk1200"}


def _q(s: pd.Series) -> str:
    return f"{s.median():+.2f} [{s.quantile(0.1):+.2f}, {s.quantile(0.9):+.2f}]"


def _concentracion(d: pd.DataFrame) -> float:
    """Mediana entre calendarios de: el mayor aumento mensual de ventaja / la suma de los aumentos."""
    conc = []
    for fotos in d["fotos"].dropna():
        f = pd.DataFrame(fotos, columns=["t", "bot", "bench", "precio"])
        dif = (f["bot"] - f["bench"]) * f["precio"]
        inc = dif.diff().fillna(dif)
        pos = inc.clip(lower=0).sum()
        conc.append(inc.max() / pos if pos > 0 else np.nan)
    return float(np.nanmedian(conc)) if conc else np.nan


def _meses_neto(d: pd.DataFrame) -> tuple[float, float, float]:
    """Medianas entre calendarios del neto mes a mes: el mayor aumento / la suma de los aumentos,
    la fracción de meses negativos y los peores 12 meses seguidos (USDT)."""
    conc, neg, peor = [], [], []
    for netos in d["netos"].dropna():
        acum = pd.Series(netos)
        inc = acum.diff().fillna(acum)
        pos = inc.clip(lower=0).sum()
        conc.append(inc.max() / pos if pos > 0 else np.nan)
        neg.append((inc < 0).mean())
        peor.append(inc.rolling(12).sum().min())
    return float(np.nanmedian(conc)), float(np.median(neg)), float(np.nanmedian(peor))


def informe_capital(df: pd.DataFrame, variantes: dict) -> None:
    """`gk` contra `gr3` con el objetivo de ingreso en USDT (criterios en el docstring)."""
    tramos = ["2021-2023", "2024-2026"]
    g = lambda periodo, modo: df[(df.periodo == periodo) & (df.modo == modo)].set_index("semilla")
    gks = [v for v in variantes if v.startswith("gk")]
    print("\nIngreso en USDT contra BTC, continuo 2021-2026 (medianas; el costo es patrimonio perdido contra el DCA "
          "por USDT de ingreso neto):")
    costo = {}
    for var in ["gr3"] + gks:
        d = g("continuo", var)
        costo[var] = -d["riqueza_vs_dca"].median() / d["neto"].median() if d["neto"].median() > 0 else np.inf
        conc, neg, peor = _meses_neto(d)
        print(f"  {var:7} capital {d['capital_medio'].median():6,.0f} · neto {d['neto'].median():+7,.0f} "
              f"({d['neto'].median() / d['capital_medio'].median() / 5.75:+.1%} anual; gana en {(d['neto'] > 0).mean():.0%}) · "
              f"BTC contra el DCA {d['ventaja_pct'].median():+.2f} % ({d['riqueza_vs_dca'].median():+,.0f} USDT) · "
              f"costo {costo[var]:.2f} · meses negativos {neg:.0%} · peores 12 meses {peor:+,.0f} · mejor mes {conc:.0%} · "
              f"atrapados a la vez {d['max_atrapados'].median():.0f} · ocioso {d['ocioso_pct'].median():.0f} % · "
              f"directo a holding {d['directo_holding'].median():,.0f} · ingreso pagado {d['ingreso_pagado'].median():,.0f}")
    for var in gks:
        print(f"\nDECISIÓN {var} − gr3 (ingreso neto pareado, mismo calendario, USDT):")
        ok1 = True
        for periodo in ["continuo"] + tramos:
            dif = (g(periodo, var)["neto"] - g(periodo, "gr3")["neto"]).dropna()
            if periodo in tramos:
                ok1 &= dif.median() > 0
            print(f"  {periodo:10} {_q(dif)} · {var} gana en {(dif > 0).mean():.0%} de {len(dif)} calendarios")
        ok2 = costo[var] <= costo["gr3"]
        p90 = g("continuo", variantes[var])["neto"].quantile(0.9)
        ok3 = g("continuo", var)["neto"].median() > p90
        ok4 = _meses_neto(g("continuo", var))[0] <= 0.5
        print(f"  (1) neto > gr3 en los dos tramos {'✔' if ok1 else '✘'} · (2) costo {costo[var]:.2f} ≤ {costo['gr3']:.2f} "
              f"{'✔' if ok2 else '✘'} · (3) neto > p90 del placebo ({p90:+,.0f}) {'✔' if ok3 else '✘'} · "
              f"(4) mejor mes ≤ 50 % {'✔' if ok4 else '✘'} → {'PASA' if ok1 and ok2 and ok3 and ok4 else 'NO PASA'}")


def informe(df: pd.DataFrame, variantes: dict = VARIANTES) -> None:
    tramos = ["2021-2023", "2024-2026"]
    filas = []
    for var, plac in variantes.items():
        g = lambda periodo, modo=var: df[(df.periodo == periodo) & (df.modo == modo)]
        cont = g("continuo")
        fila = {"variante": var, "continuo": _q(cont["ventaja_pct"]), "gana_cont": (cont["ventaja_pct"] > 0).mean()}
        ok1 = ok2 = True
        tr = tramos + (["d_2017-2020"] if var == "dca_filtro" else [])
        for t in tr:
            d = g(t)
            fila[t] = f"{d['ventaja_pct'].median():+.2f} ({(d['ventaja_pct'] > 0).mean():.0%})"
            ok1 &= d["ventaja_pct"].median() > 0
            ok2 &= (d["ventaja_pct"] > 0).mean() >= 0.60
        if plac:
            p90 = g("continuo", plac)["ventaja_pct"].quantile(0.9)
            fila["placebo_p90"] = f"{p90:+.2f}"
            ok3 = cont["ventaja_pct"].median() > p90
        else:
            fila["placebo_p90"], ok3 = "—", None
        conc = _concentracion(cont) if "fotos" in cont else np.nan
        fila["mejor_mes"] = f"{conc:.0%}" if not np.isnan(conc) else "—"
        ok4 = None if np.isnan(conc) else conc <= 0.5
        fila["criterios"] = "".join("✔" if c else ("—" if c is None else "✘") for c in (ok1, ok2, ok3, ok4))
        fila["PASA"] = "SÍ" if all(c is not False for c in (ok1, ok2, ok3, ok4)) and ok3 else "no"
        filas.append(fila)
    print("\nVentaja de BTC final contra el DCA puro, % (mediana [p10, p90]; entre paréntesis el % de calendarios que gana)")
    print("Criterios: (1) mediana > 0 en cada tramo · (2) gana ≥ 60 % en cada tramo · (3) > p90 del placebo · "
          "(4) mejor mes ≤ 50 %")
    print(pd.DataFrame(filas).set_index("variante").to_string())

    print("\nDetalle del continuo 2021-2026 (medianas):")
    for var in variantes:
        d = df[(df.periodo == "continuo") & (df.modo == var)]
        if var == "dca_filtro":
            print(f"  {var:10} USDT esperando {d['ocioso_pct'].median():.0f} % del tiempo-dinero · "
                  f"sin comprar al final {d['usdt_espera_fin'].median():,.0f} USDT")
            continue
        neto = d["realizado"] - d["atrapadas_costo"] - d["latente_fin"]
        linea = (f"  {var:10} trading neto {neto.median():+,.0f} USDT (realizada {d['realizado'].median():,.0f} − "
                 f"atrapadas {d['atrapadas_costo'].median():,.0f}) · operaciones {d['operaciones'].median():.0f}")
        if var != "actual":
            linea += (f" · ocioso {d['ocioso_pct'].median():.0f} % · atrapadas contra el día del depósito "
                      f"{d['atr_vs_dep_pct'].median():+.1f} % de BTC ({d['atr_usdt'].median():,.0f} USDT)")
        if var.startswith("gp"):
            linea += (f" · grupos abiertos {d['grupos'].median():.0f}, a la vez máx. {d['max_grupos'].median():.0f} "
                      f"(peor calendario {d['max_grupos'].max():.0f}) · ventas en grupos {d['ventas_grupos'].median():.0f}")
        if var.startswith("gc"):
            linea += (f" · grupos {d['grupos'].median():.0f} (peor calendario {d['grupos'].max():.0f}) · slots atrapados a "
                      f"la vez máx. {d['max_atrapados'].median():.0f} · un atrapado espera su TP {d['dias_atrapado_mediana'].median():.0f} "
                      f"días (mediana), el peor {d['dias_atrapado_max'].median():.0f} · atrapados abiertos al final "
                      f"{d['atrapados_fin'].median():.0f} con latente {d['latente_fin'].median():+,.0f} USDT")
        if var.startswith("gr"):
            linea += (f" · B abierto {d['grupos'].median():.0f} veces · atrapados a la vez máx. {d['max_atrapados'].median():.0f} · "
                      f"reemplazos: por depósito {d['reemplazos_deposito'].median():.0f}, por el 4.º {d['reemplazos_4'].median():.0f}, "
                      f"por B {d['reemplazos_grupo'].median():.0f}, grupo más barato a holding {d['grupo_a_holding'].median():.0f} veces "
                      f"({d['reemplazos_grupo_barato'].median():.0f} slots)")
        print(linea)
    for gp in [v for v in variantes if v.startswith(("gp", "gc", "gr")) and "b3" in variantes]:
        print(f"\nDECISIÓN {gp} − b3 (diferencia pareada de la ventaja contra el DCA, mismo calendario, puntos %):")
        pasa = True
        for periodo in ["continuo"] + tramos:
            a = df[(df.periodo == periodo) & (df.modo == gp)].set_index("semilla")["ventaja_pct"]
            b = df[(df.periodo == periodo) & (df.modo == "b3")].set_index("semilla")["ventaja_pct"]
            dif = (a - b).dropna()
            if periodo in tramos:
                pasa &= dif.median() > 0
            print(f"  {periodo:10} {_q(dif)} · {gp} gana en {(dif > 0).mean():.0%} de {len(dif)} calendarios")
        print(f"  → {'PASA' if pasa else 'NO PASA'} (mediana > 0 en 2021-2023 y en 2024-2026)")
    if "gr3" in variantes and any(v.startswith("gk") for v in variantes):
        informe_capital(df, variantes)
    d = df[(df.modo == "dca_filtro") & df.periodo.str.startswith("d_")]
    if d.empty:
        return
    print("\nFiltro sin bot con velas diarias (mediana, % de calendarios que gana):")
    for periodo, g in d.groupby("periodo", sort=False):
        print(f"  {periodo}: {_q(g['ventaja_pct'])} · gana en {(g['ventaja_pct'] > 0).mean():.0%}")
    p = df[(df.modo == "placebo_r_dca_filtro") & (df.periodo == "d_continuo")]["ventaja_pct"]
    if len(p):
        print(f"  placebo d_continuo: {_q(p)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--procesos", type=int, default=8)
    ap.add_argument("--semillas", type=int, default=200)
    ap.add_argument("--prueba", action="store_true")
    ap.add_argument("--mensual", type=int, metavar="CICLOS", help="neto mes a mes con el corte del real")
    ap.add_argument("--variantes", help="sólo estas, separadas por coma (p. ej. actual,b3,gp3)")
    args = ap.parse_args()
    variantes = {k: VARIANTES[k] for k in args.variantes.split(",")} if args.variantes else VARIANTES
    if args.prueba:
        prueba()
        return
    if args.mensual:
        OUT.mkdir(parents=True, exist_ok=True)
        informe_mensual(args.mensual, args.procesos)
        return
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    n_plac = min(N_PLACEBO, args.semillas)
    tareas = [(p, s, m) for p in PERIODOS for s in range(args.semillas) for m in variantes]
    tareas += [(p, s, pl) for p in PERIODOS for s in range(n_plac) for pl in variantes.values() if pl]
    if "dca_filtro" in variantes:
        tareas += [(p, s, "dca_filtro") for p in PERIODOS_D for s in range(args.semillas)]
        tareas += [(p, s, "placebo_r_dca_filtro") for p in PERIODOS_D for s in range(n_plac)]
    with Pool(args.procesos, initializer=_init) as pool:
        df = pd.DataFrame(pool.map(correr, tareas, chunksize=4))
    salida = OUT / ("mejoras.csv" if variantes is VARIANTES else f"variantes_{'_'.join(variantes)}.csv")
    df.drop(columns=["fotos", "netos"], errors="ignore").to_csv(salida, index=False)
    print(f"{len(tareas)} corridas en {time.time() - t0:.0f} s → {salida}")
    informe(df, variantes)


if __name__ == "__main__":
    main()
