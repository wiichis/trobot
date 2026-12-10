# Bot BTC por rangos en real — hitos y criterios

Tres versiones, cada una con sus reglas fijadas antes de operar:
- **v0.4** (24/10/2026 → la migración): A · E4 0,5 · S4 0,75 · G4 con reposición parcial y cierre forzado el día 3. Lo que sigue en la sección "v0.4" quedó como estaba.
- **Lotes de 3 ciclos** (02/11/2026 → el deploy de A y B).
- **Lotes de 3 ciclos con dos grupos, A y B** (desde el deploy, decidido el 09/11/2026): lo que rige ahora.

## Dos grupos, A y B (fijado el 09/11/2026, antes de desplegar)

### Qué se prueba

- **Reglas** (`MotorAB` de `pkg/btc_rangos_lotes.py`, la variante `gr3` de `scripts/btc_rangos_lotes_sim.py`; la simulación corre la misma clase):
  - **Grupo A**: los slots 1-3 con el 4.º. Funciona como los lotes de 3 ciclos.
  - **Grupo B**: los slots 5-7 (en los avisos, B1-B3). Como máximo hay dos grupos.
  - **Depósito**:
    - primero reemplaza a cada atrapado que cubre por sí solo, de A o de B, del más barato al más caro; su BTC pasa a holding;
    - con lo que sobra, si quedan atrapados sin cubrir y **A y B están los dos atrapados**, el grupo más barato (la suma del costo de sus atrapados) pasa a holding, sin importar el monto, y recibe el depósito;
    - si quedan atrapados sin cubrir y no están los dos grupos atrapados, el resto va al 4.º slot, como hoy;
    - sin atrapados: con A entero libre, va en tercios a A; con algún slot de A abierto, **abre B en tercios**; con B también ocupado, va al grupo con menos slots abiertos (empate: A).
  - **B cubre a A**: un slot libre de B cuyo USDT cubre a un atrapado de A lo reemplaza. El BTC de A pasa a holding y el dinero de B, con sus ciclos contados, pasa a ese slot.
  - **Ganancia de B**: el 90 % queda en su slot y el 10 % va a holding. Cuando el lote del slot cumple sus 3 ciclos, el capital compra holding y la ganancia acumulada pasa a A.
  - **1 compra por día por grupo**. Dentro del grupo entra el slot libre que lleva más tiempo esperando.
- **Decisión del usuario (09/11)**: quiere poder depositar en cualquier momento, incluso cuando le toque comprar más BTC, sin que el dinero espere detrás de slots abiertos. Hoy tiene los 3 slots abiertos a ~−7 % sin atrapar y quiere depositar 500.
- **Lo que dice la simulación** (200 calendarios, 2021-2026; las variantes del día están en [btc_rangos_lotes_informe.md](btc_rangos_lotes_informe.md)):
  - **BTC contra el DCA puro**: −1,12 %. Los lotes de 3 ciclos dan −1,20 %.
  - **Contra los lotes de 3 ciclos, mismo calendario**: +0,11 pp (2021-2023 −0,04, 2024-2026 +0,09). Es un empate, así que **no pasa** el criterio fijado (> 0 en los dos tramos). Lo que gana es flujo: como máximo 6 atrapados a la vez y 21 % de USDT quieto, contra 25 %.
  - **Lo que hace el bot solo** (200 + 500/mes, 4 años): realiza +1.200 a +1.600 USDT y pierde entre 900 y 1.500 en atrapados. El neto queda entre −207 y +234 USDT. El capital que opera se queda en ~300-900 USDT y el resto termina en holding.
- **Sin cambios**: la señal, el TP, los 3 ciclos, el atrapado (−10 % o 30 días), los cortes automáticos y la detección de depósitos (tope de 500 por depósito).

### Cómo se mide

- Igual que los lotes de 3 ciclos: neto del ciclo en `mensual.csv` y BTC contra el DCA puro.
- **En `mensual.csv` no cambian las columnas**: `reemplazos_deposito` incluye los del grupo más barato y `reemplazos_4` los que cubre B. El detalle está en `st` de `estado.json` (`reemplazos_grupo`, `reemplazos_grupo_barato`, `grupo_a_holding`, `grupos`).
- La sombra en papel corre la misma regla con los mismos depósitos. Los experimentos `exp_b1` y `exp_v04` siguen como estaban.

### Hitos

| Hito | Fecha | Qué se mira | Qué decide |
|---|---|---|---|
| N0: migración | la primera corrida después del deploy | Respaldo en `real_lotes_<fecha>/`. A queda igual: mismos slots y mismas cantidades en sus ventas. B queda vacío. Contra BingX directo: BTC = slots + holding y USDT = bot + `usdt_ajeno`. | Si no coinciden, se apaga (`enabled: false`) y se corrige |
| N1: depósito de 500 | cuando el usuario deposite | En `depositos.csv`, que abra B (166,67 por slot) y que el aviso lo diga. B compra una vez por día como máximo, con sus ventas `BRS5`-`BRS7`. Todo contra los saldos de BingX. | Lo mismo |
| N2: primer reemplazo por B o por el grupo más barato | cuando pase | La venta al TP cancelada antes, el BTC en holding y el slot con el dinero nuevo, contra BingX | Lo mismo |
| M2: primer corte | 03/12/2026 | Como en los lotes de 3 ciclos | Lo mismo |
| **H3: veredicto** | **03/06/2027** | Los mismos cuatro criterios | Seguir, ajustar o apagar |


## Lotes de 3 ciclos (fijado el 02/11/2026, antes de desplegar)

### Qué se prueba

- **Reglas** (`pkg/btc_rangos_lotes.py`, las mismas de la simulación de lotes, variante B):
  - **Depósitos**: cada depósito de USDT en spot es un lote, repartido en tercios entre los 3 slots. Cada tramo hace 3 ciclos (compra → venta al TP) y después su capital compra BTC de holding.
  - **Ganancia**: 90 % queda en el bot y 10 % compra BTC de holding.
  - **Atrapados**: un slot queda atrapado si cae −10 % desde su entrada o lleva 30 días abierto. Espera con su venta al TP. Lo reemplaza el primer depósito que cubra su costo, y entonces su BTC pasa a holding. Si el depósito no lo cubre, el USDT opera como un 4.º slot.
  - **El día 3**: no hay cierre forzado. Es sólo un corte contable.
  - **Entrada y salida**: las mismas de v0.4.
- **Capital**: los 186,65 USDT de v0.4. Los 3 slots abiertos pasan a ser tramos del lote inicial, con 0 ciclos contados desde la migración.
- **Decisión del usuario (02/11)**: no deposita hasta mediados de mes. Con v0.4, el cierre del 03/11 sin depósito dejaba al bot quieto un mes.
- **Lo que dice la simulación** (200 calendarios de depósitos al azar, 2021-2026; [btc_rangos_lotes_informe.md](btc_rangos_lotes_informe.md)):
  - **BTC contra el DCA puro**: −1,20 % (gana en el 6 % de los calendarios). Con 2021-2023 da −0,88 % y con 2024-2026 −1,99 %.
  - **Contra la regla v0.4**: con los mismos depósitos, v0.4 da −1,30 % en todo el período y +0,23 % en 2024-2026.
  - **Neto del trading**: +232 USDT en 6 años. Es positivo, pero lo come el USDT quieto (25 % del tiempo).
  - **Criterios**: pasa 1 de 4 (sólo el d).

### Cómo se mide (definiciones fijas)

- **Neto del ciclo** (corte del día 3, `mensual.csv`) = ganancia realizada − costo de las atrapadas reemplazadas en el ciclo − el aumento de la pérdida latente de lo abierto.
  - El % es sobre el capital del bot al empezar el ciclo.
  - **La ganancia realizada sola no cuenta.**
  - El primer corte va desde el arranque del 25/10 hasta el primer día 3 posterior a la migración, e incluye lo realizado con v0.4.
- **BTC contra el DCA puro**: holding + BTC en slots + USDT del bot ÷ precio, contra el DCA puro.
  - El DCA puro compra BTC con cada depósito en la hora en que llega, con los mismos costos.
  - Al capital inicial lo compra al precio del arranque (80.877,24, el 25/10), igual que la simulación.
- **Costo de ejecución**: igual que en v0.4, más la ganancia real contra la de la sombra en papel, que recibe los mismos depósitos (`depositos.csv` del real).
- **Tablero**: `python3 scripts/btc_rangos_hitos.py`.

### Lo que la simulación espera, para no confundir suerte con ventaja

El neto del ciclo sigue al precio de BTC (correlación 0,77). Medianas de 3.350 ciclos, de 50 calendarios de 2021-2026 (`scripts/btc_rangos_lotes_sim.py --mensual 3`):

| BTC en el ciclo | neto mediano | ciclos con neto ≥ 0 |
|---|---|---|
| cae más de 5 % | −9,8 % | 5 % |
| entre −5 % y +5 % | +1,1 % | 61 % |
| sube más de 5 % | +9,6 % | 97 % |

El neto medio es de +0,68 % por ciclo. Cada corte compara el neto real con la fila que le corresponde, y el aviso de Telegram lo muestra. Si BTC sube, el bot va a ganar: eso no prueba nada.

### Hitos

| Hito | Fecha | Qué se mira | Qué decide |
|---|---|---|---|
| M0: migración | la primera corrida después del deploy | Respaldo en `real_v04_<fecha>/`. Las 3 órdenes de venta siguen vivas. Se contrastan contra BingX directo: BTC = slots + holding, y USDT = bot + `usdt_ajeno`. | Si no coinciden, se apaga (`enabled: false`) y se corrige |
| M1: primer depósito | ~15/11/2026 | El depósito detectado en `depositos.csv`, y si reemplaza a un atrapado o va en tercios, todo contra los saldos de BingX. La sombra lo aplica en la misma hora. | Lo mismo |
| M2: primer corte | 03/12/2026 | La fila de `mensual.csv` contra un cálculo independiente con `operaciones.csv` y los precios | Lo mismo |
| H2: lectura intermedia | 03/02/2027 | El tablero completo | Nada, salvo fallas técnicas |
| **H3: veredicto** | **03/06/2027** (6 ciclos completos desde el 03/12) | Los cuatro criterios de abajo | Seguir, ajustar el monto o apagar |
| Extensión | 03/12/2027 | Si al 03/06 no hubo al menos 2 ciclos con BTC −5 % o peor, el criterio c no se puede evaluar y la prueba se alarga | |

### Criterios del veredicto (H3): funciona si cumple todos

Los mismos de v0.4:
- **a.** Neto medio de al menos **+1 % al mes** sobre los ciclos completos. La simulación da +0,68 %.
- **b.** BTC total **igual o mayor** que con el DCA puro. La simulación da −1,20 %.
- **c.** En los ciclos en que BTC cae más de 5 %, el neto medio **no es negativo**. En la simulación, sólo el 5 % de esos ciclos tienen neto ≥ 0.
- **d.** Ningún ciclo explica más del 50 % del neto.

### Cortes automáticos (el bot pausa las compras, las ventas siguen y avisa)

- El **neto acumulado** de los cortes baja del **−25 % de todo lo depositado**, capital inicial incluido (`pausa_si_neto_menor_pct_depositado`). Hasta el 09/12/2026 era −45 USDT fijos (~25 % de los 186,65 del arranque).
- **Cada hora**:
  - la cuenta spot tiene menos BTC que los slots abiertos, descontando lo ya vendido de una venta llena en parte;
  - o tiene menos USDT que lo que el bot cree tener, más `usdt_ajeno`.
- Una compra queda sin confirmar, o una comisión aparece cobrada en un activo desconocido.

La pausa también frena la compra de holding. La levanta una persona, después de revisar.

### Lo que no se toca durante la prueba

- **La combinación**: el bot rechaza correr si la config cambia contra el estado guardado.
- **Los depósitos**:
  - el usuario deposita lo que quiera y cuando quiera;
  - **todo USDT que aparezca en spot es del bot**, desde 15 USDT (lo menor se acumula hasta llegar);
  - el tope es de 500 USDT por depósito, y el exceso queda aparte en `usdt_ajeno`.

### Experimentos en papel junto al real (fijado el 02/11/2026, antes de desplegar)

Corren desde el deploy, sin Telegram (`pkg/btc_rangos_experimentos.py`). Arrancan del mismo punto que el real (los 3 slots abiertos del 02/11) y usan los mismos depósitos (`real/depositos.csv`).

| | Regla | En la simulación (BTC contra el DCA) |
|---|---|---|
| `exp_b1` | Lotes de **1 ciclo**: cada depósito vende una vez al TP y pasa a holding | −0,65 % en 2021-2026, la mejor del total |
| `exp_v04` | La **v0.4**: cierre forzado el día 3; los depósitos entran en el cierre y hasta entonces quedan en USDT | +0,23 % en 2024-2026, la mejor de ese tramo |

- **Medida**: patrimonio en BTC (BTC + USDT ÷ precio), todos al mismo precio, contra el real y contra un DCA puro calculado aparte (el capital a 80.877,24 y cada depósito en su hora).
- **Dónde se ve**: la sección 4 de `scripts/btc_rangos_hitos.py`; con `--json` da la tabla y la serie para el tablero web.
- **Criterio del usuario**: el **30/11** se revisa cómo van, **sin cambiar el real** por el resultado de un mes. Con la misma señal y el mismo TP, lo que cambia es cuánto tiene cada uno en BTC, así que el mes lo decide sobre todo BTC: si sube fuerte, se espera que gane la v0.4; si va de lado, los lotes de 3; si cae, la v0.4 (con el depósito en USDT).

## v0.4 (fijado el 24/10/2026, antes de operar; vigente hasta la migración)

### Qué se prueba

- **Combinación**: A · E4 0,5 · S4 0,75 · G4, con reposición parcial. Es la misma del papel.
- **Capital**: 186,65 USDT en BingX spot (todo el saldo; el usuario pidió usarlo entero en vez de 180).
- **Decisión del usuario**: pasar a real sin esperar meses de papel, porque el monto es chico, e ir midiendo.
- **Lo que dice el backtest**: no pasa los criterios. En 69 meses de 2021-2026, la ganancia realizada fue de ~5 %/mes y el neto, con el costo de las atrapadas, de −0,03 %/mes. Ver [btc_rangos_fase2_informe.md](btc_rangos_fase2_informe.md).
- **Para qué sirve la prueba en real**: confirmar o refutar eso con plata de verdad, y medir lo que el backtest no puede: deslizamiento, comisiones, rechazos.

### Cómo se mide (definiciones fijas)

- **Neto** = ganancia realizada − costo de las atrapadas en cada cierre − pérdida latente de lo que siga abierto el día de la evaluación. **La ganancia realizada sola no cuenta**: en el backtest superó el 1 % mensual en el 100 % de las ventanas de 3, 6 y 12 meses, porque un bot que nunca vende con pérdida siempre muestra ganancia.
- **BTC contra el DCA puro**: (holding + BTC en slots + USDT del bot ÷ precio) contra el DCA comprado el mismo día de cierre con el capital inicial guardado en USDT.
- **Costo de ejecución**:
  - deslizamiento de cada compra contra el mejor precio de venta del libro al mandarla (`ordenes.csv`);
  - ganancia real contra la del papel en las mismas operaciones;
  - comisiones cobradas.
- **Tablero**: `python3 scripts/btc_rangos_hitos.py`.

### Lo que el backtest espera, para no confundir suerte con ventaja

En unos pocos meses, el neto se mueve casi igual que el precio de BTC (correlación 0,92). Neto mensual mediano en 2021-2026:

| BTC en el ciclo | neto mediano | meses con neto ≥ 0 |
|---|---|---|
| cae más de 5 % | −10,1 % | 0 de 20 |
| entre −5 % y +5 % | −0,8 % | 45 % |
| sube más de 5 % | +9,1 % | 93 % |

Cada cierre mensual compara el neto real con la fila que le corresponde. Si BTC sube, el bot va a ganar: eso no prueba nada.

### Hitos

| Hito | Fecha | Qué se mira | Qué decide |
|---|---|---|---|
| H0: primera compra y primera venta | apenas pasen | El fill del exchange coincide con lo que registró el bot. Deslizamiento contra el supuesto de 5 bps. Comisión cobrada contra el 0,1 %. | Si no coinciden, se pausa y se corrige el código |
| H1: primer cierre (parcial, ~10 días) | 03/11/2026 | DCA detectado, reposición de slots y compra de holding verificados contra los saldos de BingX | Lo mismo que H0 |
| H2: lectura intermedia | 03/01/2027 | El tablero completo | Nada, salvo fallas técnicas (cortar en una caída es reaccionar al ruido) |
| **H3: veredicto** | **03/05/2027** (6 ciclos completos) | Los cuatro criterios de abajo | Seguir, ajustar el monto o apagar |
| Extensión | 03/11/2027 | Si al 03/05 no hubo al menos 2 ciclos con BTC −5 % o peor, el criterio c no se puede evaluar y la prueba se alarga | |

### Criterios del veredicto (H3): funciona si cumple todos

- **a.** Neto medio de al menos **+1 % al mes** sobre los ciclos completos. Es la meta del usuario.
- **b.** BTC total **igual o mayor** que con el DCA puro.
- **c.** En los ciclos en que BTC cae más de 5 %, el neto medio **no es negativo**. Es el criterio que distingue una fuente de ingreso aparte de una apuesta a que BTC sube; en el backtest no se cumplió nunca.
- **d.** Ningún ciclo explica más del 50 % del neto.

### Cortes automáticos (el bot pausa las compras, las ventas siguen y avisa)

- El **neto acumulado** baja de **−45 USDT** (~25 % del capital), medido en cada cierre (`pausa_si_neto_menor_usdt`).
- La cuenta spot tiene menos BTC que los slots abiertos, o menos USDT que lo que el bot cree tener en un cierre.
- Una compra queda sin confirmar.
- Una comisión aparece cobrada en un activo desconocido.

La pausa la levanta una persona, después de revisar.

### Lo que no se toca durante la prueba

- **La combinación**: el bot rechaza correr si la config cambia contra el estado guardado.
- **El monto del DCA**: el usuario deposita lo que quiera antes de cada día 3, con un tope que toma el bot de 500 USDT. Queda registrado en `mensual.csv` como `deposito_detectado`.

## Bitácora

| Fecha (UTC) | Qué pasó |
|---|---|
| 24/10 | Clave spot verificada: permisos de lectura y trading spot, sin futuros, sin retiro, IP 98.81.217.194. El server sale por IPv6, así que `bingx_spot` fuerza IPv4. Prueba de humo OK: orden límite creada, hallada por `clientOrderID` y cancelada. |
| 25/10 00:01 | Arranque con 186,65 USDT (deja aparte 0,009 USDT como `usdt_ajeno`). La sombra en papel arranca en la misma vela. El aviso dice "187" por el redondeo al mostrarlo. |
| 26/10 02:01 | **H0, primera compra ✅.** Slot 1: 0,000781 BTC por 62,21 USDT, precio medio 79.650,02, contra un ask de 79.660,47 al mandarla, o sea −1,3 bps: mejor que los +5 bps que supone el backtest. Comisión 0,000000781 BTC (0,1 %). Quedan 0,000780 BTC tras redondear al step; el polvo de 0,00000022 BTC pasa a holding. Venta límite al TP en 81.222,08. Los saldos de BingX coinciden exactos con el bot: 124,4524144 USDT libres, 0,00078 BTC bloqueados en la orden de venta y 0,00000022 BTC libres. El papel tomó la misma decisión, en el slot 1 a 79.796, y la registra a las 03:01. |
| 27-28/10 | Se simularon los lotes de ciclos y dos mejoras (menos ciclos y filtro de tendencia a los depósitos): 0 de 8 le ganan al DCA. **Decisión del usuario: el real sigue como está**, sin cambiar reglas durante la prueba. Informe: [btc_rangos_lotes_informe.md](btc_rangos_lotes_informe.md). |
| 27/10 22:01 | **H0, primera venta ✅.** La venta límite del slot 1 se llenó a 81.148,99 y cobró la comisión en USDT (0,1 %). Al 02/11 suman 4 ventas al TP: +3,62 USDT realizados, +0,20 por encima del papel en las mismas operaciones. 7 compras con deslizamiento mediano de 0 bps contra el ask. Saldos y órdenes vivas comparados directo contra BingX: coinciden exactos. |
| 02/11 | **Decisión del usuario: no deposita hasta mediados de mes y pasa a "reponer sólo cuando hay dinero"** (lotes de 3 ciclos, sin corte el día 3, como en [btc_rangos_lotes_informe.md](btc_rangos_lotes_informe.md)). El neto al 02/11 era de ≈ −0,5 USDT con BTC −4,6 % en el ciclo (el backtest esperaba −0,8 %). Con la regla actual, el cierre del 03/11 sin depósito habría atrapado los 3 slots (~4 USDT) y dejado al bot quieto. **Se posterga el cierre**: `dia_cierre` 3 → 28 en la config y en el estado del real y del papel; no hay cierre hasta el 28/11 y los slots siguen con sus ventas al TP. H1 queda sin efecto; los hitos se reinician con las reglas nuevas. |
| 02/11 | **Experimentos en papel** (lotes de 1 ciclo y v0.4), decididos con el usuario antes del deploy: corren junto al real desde el mismo punto y con los mismos depósitos; se revisan el 30/11 sin cambiar el real. Ver la sección de experimentos arriba. |
| 02/11 23:01 | **M0, migración a lotes de 3 ciclos ✅.** Deploy a las 22:03 UTC; la primera corrida migró el real, la sombra y `exp_b1` (respaldos `real_v04_202611022301`, `papel_v04_…`, `exp_b1_v04_…`); `exp_v04` arrancó del estado del papel de las 17:00 y cierra el 03/11 00:00. Contra BingX directo: BTC 0,002396444 = slots + holding del bot; USDT 1,22217461 = USDT del bot 1,21309459 + `usdt_ajeno` 0,00908002; las 3 ventas límite siguen PENDING con la misma qty y el mismo TP que calcula el motor. Sin pausa. Al precio de 76.933, el real tiene +4,68 % de BTC contra el DCA puro (que compra los 186,65 a 80.877,24 el 25/10). |
| 03/11 00:01 | **Corrida caída al reemplazar un TP.** El R de 14 días subió de ~2,06 % a 2,32 % y tocaba reponer las 3 ventas. BingX canceló la del slot 1, pero el query siguiente contestó 100404 ("order not exist") y la corrida se cortó: el slot 1 quedó una hora sin venta y los slots 2 y 3 al precio viejo. No se perdió nada: el corte contable del día 3 quedó guardado en el estado y el saldo no cambió. Arreglo: `esperar_terminada` reintenta también el 100404 (48999a5, desplegado a las 00:14), con un test que reproduce la respuesta. |
| 03/11 01:01 | La corrida siguiente colocó las 3 ventas al TP nuevo (82.172,29 / 79.171,00 / 79.375,61), con el aviso falso de "cancelada por fuera" del slot 1. Escribió el corte del 2026-10 en `mensual.csv` (neto −1,45 USDT, con el latente). Contra BingX directo: 3 ventas PENDING, BTC bloqueado 0,002395 = los 3 slots, libre 0,00000144 = holding, USDT 1,22217461 sin cambio. `exp_v04` cerró su ciclo: 3 slots atrapados a holding. |
| 04/11 15:01-16:01 | Se llenaron las ventas de los slots 2 y 3 (79.089,24 y 79.293,64; +0,89 USDT cada una) y a las 16:01 se recompró el slot 2: 0,000793 BTC a 80.456,85. Como BTC siguió subiendo después de vender, la ventaja contra el DCA bajó de +4,68 % a +3,34 %: es el costo de la regla cuando BTC sube, no una falla. El usuario no vio el aviso de la compra y sí el del papel, que llega una hora después. El log dice que el aviso del real salió a las 16:01:03 con HTTP 200 al mismo chat. Desde el 05/11 el log guarda el `message_id` de Telegram (`ok:msg=<n>`), así que la entrega se puede probar desde el server. |
| 05/11 02:24 | **Revisión contra BingX directo: coincide.** 2 ventas PENDING (slot 1 a 82.087,43 y slot 2 a 81.773,67); BTC bloqueado 0,001568 = los 2 slots; libre 0,00000165 = holding; USDT 65,50272507 = USDT del bot 65,49364505 + `usdt_ajeno`. Al 05/11: 8 compras con deslizamiento mediano de 0 bps, 6 ventas por TP, +5,40 USDT realizados, sin atrapados ni pausa. Desde la migración falta una sola corrida horaria, la del 03/11 00:01. |
| 09/11 | **Decisión del usuario: dos grupos, A y B** (`gr3`), después de simular 5 variantes en el día. Los 3 slots de A estaban abiertos a ~−7 % sin atrapar y un depósito iba a quedar esperando detrás de ellos. La simulación empata con los lotes de 3 ciclos (+0,11 pp); el usuario la elige por el flujo. Capital del bot en la simulación: no crece (se queda en los depósitos de 1-2 meses). |
| 10/11 03:30 | **Foto de prod para las pruebas** (`tests/datos/btc_rangos_lotes_20261110/`). Contra BingX directo: USDT 1,73892737 = bot 1,72984735 + `usdt_ajeno` 0,00908002; BTC bloqueado 0,002361 = los 3 slots; libre 0,000001857 = holding; 3 ventas PENDING (82.178,11 / 81.864,00 / 81.711,58). Con BTC a ~75.000 los slots están a −6,5 / −6,7 / −7,0 % y se atrapan por los 30 días el 27/11, el 04/12 y el 05/12. |
| 10/11 04:01 | **N0, migración a A y B ✅.** Deploy a las 03:42 UTC (`61427e4`). La corrida de las 04:01 migró el real y la sombra (respaldos `real_lotes_202611100401` y `papel_lotes_202611100401`); `exp_b1` y `exp_v04` siguen con sus reglas. Contra BingX directo: USDT 1,73892737 = bot + `usdt_ajeno`; BTC 0,002362857 = slots + holding (bloqueado 0,002361); las 3 ventas de A siguen PENDING con la misma qty y el mismo precio (82.178,11 / 81.864,00 / 81.711,58). B vacío, sin atrapados, sin pausa. Aviso "Pasa a dos grupos" entregado (`ok:msg=158967`). |
| 11/11 | **El usuario corrige el objetivo: el bot es un complemento del holding, no un competidor del DCA.** Tiene que generar USDT disponible cuando BTC está lateral. Se simularon 16 variantes con ese criterio (neto por ciclo lateral, sin empeorar en caída): freno de volatilidad en lugar del tope diario (idea del usuario), operar sólo con ADX diario bajo, caída de entrada y TP más grandes, velas de 15 y 5 min y compra con orden límite. **Ninguna pasa; el real sigue con `gr3`**, con su tope de 1 compra por día y su vela de 1 h. Dato nuevo: de los +263 USDT de neto de `gr3` en la simulación, los ciclos laterales aportan +155; `exp_b1` es el más cercano al objetivo en porcentaje. Detalle en la sección del 11/11 de [btc_rangos_lotes_informe.md](btc_rangos_lotes_informe.md). El 30/11 los experimentos se miran con la tabla por régimen. |
| 30/11 22:01 | **N2, primer reemplazo por el grupo más barato ✅.** Depósito de 193,33 USDT (lote 2) con BTC a ~58.990 y los 5 slots abiertos atrapados. Reemplazó a A2 y A3 (63,80 y 63,76, cada uno cubierto por sí solo); con A y B todavía atrapados, A (169,95) era más barato que B (333,25) y A1 pasó a holding también. Las 3 ventas de A se cancelaron; holding 0,000781 → 0,004739 BTC; A quedó libre con 21,97 / 85,96 / 85,92 USDT; B sigue atrapado con sus ventas. Costo de atrapadas +64,4 USDT. Antes de la corrida se simuló el paso sobre una copia del estado de prod y dio lo mismo. Contra BingX el 01/12 19:01: USDT 194,76099 = bot 194,75191 + `usdt_ajeno`; BTC libre 0,004738684 = holding; bloqueado 0,004517 = las ventas de B2 y B3. |
| 01/12 | **Aviso de retiro a la wallet fría** (pedido del usuario): `btc_real_retiro`, una vez por día desde las 12 UTC, cuando el holding en spot llega a 0,005 BTC y la comisión de la red BTC es ≤ 1 % del monto, o la última semana del trimestre. Comisión confirmada por API: 0,00005 BTC (1 % de 0,005). El monto sale de BingX (BTC menos el de los slots), así que lo ya retirado no se vuelve a avisar. Regla en la sección 7 de [reglas_bot_btc.md](reglas_bot_btc.md). Con el holding de hoy (0,004739) avisaría el 25/12 por el trimestre, con 1,06 % de comisión, salvo que antes llegue a 0,005. |
| 03/12 00:01 | **Freno por pérdida.** El corte del ciclo 2026-11 dio −129,27 USDT (realizado +4,68, atrapadas −70,50, latente −63,45; casi todo de B2 y B3, comprados a ~73.700, con BTC a 58.969). Acumulado −130,73, bajo el límite de −45: el bot pausó las compras y la de holding; las ventas siguieron. El papel no tiene freno y siguió comprando (4.º slot el 08/12 a 47.452, vendido el 09/12 con +1,67; A1 el 10/12 a 49.754). |
| 10/12 02:22 | **Decisión del usuario: se levanta la pausa** (`pausa: null` en el estado; respaldo `estado.pre_quitar_pausa_202612100222.json`) y **el freno pasa a ser relativo**: −25 % de todo lo depositado (1.122,59 USDT al 10/12 → −280,65). El −45 se había fijado con 186,65 de capital y no crecía con los depósitos. El resumen diario muestra ahora el neto del ciclo en curso y el acumulado si cortara ese día, contra el freno. |
