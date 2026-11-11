# Bot BTC por rangos — lotes de 4 ciclos y mejoras contra el DCA (27-28/10/2026)

**Decisión del usuario (28/10):** el bot real sigue en prod como está, con A · E4_0.5 · S4_0.75 · G4, reposición parcial y cierre el día 3. Se observa cómo evoluciona según los hitos de [btc_rangos_real_hitos.md](btc_rangos_real_hitos.md).

**Decisión del usuario (02/11):** pasar el real a lotes de **3 ciclos**, variante B y sin filtro. El motivo: no va a depositar hasta mediados de mes, y con la regla v0.4 el cierre del día 3 sin depósito deja al bot quieto. Los 3 ciclos no estaban simulados y se agregaron después de la decisión, como información (sección 7). El motor de lotes se movió a `pkg/btc_rangos_lotes.py`, y la simulación, el papel y el real usan ese mismo código. Con el motor movido, las 7.600 corridas de la simulación dan idénticas.

- **Script:** `scripts/btc_rangos_lotes_sim.py` (el motor está en `pkg/btc_rangos_lotes.py`). `--prueba` corre 5 pruebas: caso a mano, atrapado y 4.º slot, filtro, contraste exacto con `pkg/btc_rangos_motor.py` y filtro siempre en COMPRA = sin filtro. La corrida completa tarda ~5 min en el Mac.
- **Datos:** `archivos/btc_rangos/lotes_sim/`, con `corridas.csv`, `mejoras.csv`, `b1_mensual.csv`, `b1_mensual_por_calendario.csv` y `b3_mensual_cortes.csv`. `--mensual 3` genera este último en ~10 s.

## Qué se probó

La regla que propuso el usuario:
- **Lotes**: cada depósito es un lote que se reparte en tercios entre 3 slots compartidos. Cada tramo hace hasta 4 ciclos (compra → venta en el TP) y después su capital compra BTC de holding (subcuenta → billetera fría).
- **Ganancia**: es del bot, con G4 (90 % se reinvierte y 10 % va a holding).
- **Atrapados**: no hay corte el día 3. Un slot queda atrapado a −10 % de su entrada o a los 30 días. Lo reemplaza el USDT nuevo que cubre su costo; si no alcanza, ese USDT opera como un 4.º slot temporal.

Las condiciones de la simulación:
- **Depósitos**: 200 calendarios al azar de 100-900 USDT por mes, en 1-3 compras.
- **Velas**: spot de 1 h, de 2021-01-03 a 2026-10-03.
- **Costos**: comisión 0,1 % y slippage 0,05 % por lado.
- **Referencia**: el DCA puro, que compra BTC con cada depósito en su misma vela.

## Resultados

### 1. Lotes de 4 ciclos: pierden contra el DCA

| BTC final contra el DCA puro (mediana) | 2021-2026 | 2021-2023 | 2024-2026 |
|---|---|---|---|
| Regla actual | −1,30 % | −1,59 % | +0,23 % |
| Lotes, variante A (literal) | −15,0 % | −13,5 % | −5,5 % |
| Lotes, variante B | −1,73 % | −1,15 % | −2,84 % |

- **Variante A:** la regla no decía qué hacer con los depósitos si el 4.º slot quedaba abierto. Esperando a que vendiera, un calendario acumuló 10.561 USDT ociosos durante 2 años.
- **Variante B:** ese USDT cuenta para reemplazar a un atrapado aunque el 4.º esté abierto. Es la versión de referencia.

### 2. Lo que produce sólo el trading (variante B, 2021-2026)

- **Neto en USDT:** +307 (ganancia de las ventas 2.857 − atrapadas 2.511 − abierto al final 41). Es positivo en el 82 % de los calendarios.
- **Neto sobre el capital que opera el bot:** +5,5 % anual. Ese capital es de unos 800-1.300 USDT.
- **Por año:** 2021 +12,9 %, 2022 −52,0 %, 2023 +53,6 %, 2024 +41,8 %, 2025 −2,2 %, 2026 −0,4 %.
- **Por qué igual pierde en BTC:** el +5,5 % no compensa el USDT quieto (23 % del tiempo) mientras BTC sube.

### 3. Cómo se miden las atrapadas: contra el día del depósito

El usuario objetó, con razón, que comparar el precio de las atrapadas con el precio medio de todo el DCA (+16,9 %) era injusto. Medido contra el precio de mercado del día en que llegó cada depósito:

| Cuándo quedó atrapado el dinero | % del dinero atrapado | Precio contra el día del depósito |
|---|---|---|
| En su 1.ª compra | 28 % | −0,1 % (igual que el DCA) |
| Tras 1 ciclo | 28 % | +2,6 % |
| Tras 2 ciclos | 22 % | +4,9 % |
| Tras 3 ciclos | 22 % | +8,8 % |

- **Comprar en caída ahorra poco:** las entradas salen −0,48 % bajo el precio medio de las 24 h previas.
- **Lo que pesa es el tiempo:** el dinero que ya hizo ciclos vuelve a entrar 2 o 3 semanas después, más caro.
- **En total**, el dinero atrapado obtuvo −2,8 % de BTC contra el DCA.

### 4. Movimientos por mes (variante B; mediana de 30 calendarios)

| | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|
| Ciclos por mes | 8,1 | 4,2 | 10,7 | 9,5 | 7,4 | 6,6 |
| Órdenes por mes | ~18 | ~9 | ~24 | ~22 | ~17 | ~15 |

### 5. Mejoras probadas (28/10): 0 de 8 pasan

Los criterios se fijaron antes de correr:
1. Mediana de la ventaja de BTC > 0 en 2021-2023 y en 2024-2026.
2. Gana en ≥ 60 % de los calendarios en cada tramo.
3. Su mediana supera al percentil 90 de su placebo.
4. Ningún mes explica más del 50 % de los aumentos de ventaja.

| Variante | 2021-2026 | 2021-2023 | 2024-2026 | Trading neto | USDT quieto |
|---|---|---|---|---|---|
| Regla actual | −1,30 % | −1,59 % | +0,23 % | +27 | — |
| 1 ciclo por lote | **−0,65 %** | −0,62 % | −0,65 % | +146 | 32 % |
| 2 ciclos | −0,90 % | −0,75 % | −1,20 % | +204 | 27 % |
| 3 ciclos (02/11, después de la decisión) | −1,20 % | −0,88 % | −1,99 % | +232 | 25 % |
| 4 ciclos (B) | −1,73 % | −1,15 % | −2,84 % | +307 | 23 % |
| Filtro + 1 ciclo | −0,80 % | −0,12 % | −1,39 % | +272 | 68 % |
| Filtro + 2 ciclos | −1,54 % | −0,97 % | −2,10 % | +40 | 50 % |
| Filtro + 4 ciclos | −2,55 % | −1,64 % | −3,58 % | +402 | 36 % |
| Filtro solo, sin bot | −1,15 % | −1,35 % | −0,23 % | — | — |

- **Filtro de tendencia:** con la ventana T1 (cierre diario sobre la media de 100 días), el depósito en VENTA espera en USDT.
- **Filtro solo, con velas diarias 2017-2026:** −0,18 %; gana en el 45 % de los calendarios. Le gana a su placebo (−1,26 %), pero no al DCA.
- **Filtro con el bot:** empeora a todas las variantes en 2024-2026.
- **Menos ciclos es mejor:** con 1 ciclo, las atrapadas quedan iguales al día del depósito (+0,2 %). Pero el lote termina comprando BTC más o menos al precio de su venta, y lo que gana en la operación lo devuelve al recomprar.

### 6. Rendimiento crudo con 1 ciclo por lote (mediana de 50 calendarios)

| Año | Capital en el bot | Ventas al mes | % crudo al mes | % neto al mes |
|---|---|---|---|---|
| 2021 | 209 | 5,5 | +9,95 % | +3,63 % |
| 2022 | 243 | 4,3 | +5,14 % | −2,60 % |
| 2023 | 234 | 6,0 | +4,14 % | +3,30 % |
| 2024 | 218 | 7,0 | +6,16 % | +3,58 % |
| 2025 | 258 | 4,7 | +3,52 % | +0,42 % |
| 2026 (ene-sep) | 260 | 3,8 | +2,94 % | −1,02 % |
| **Todo el período** | | | **+4,94 %** | **+0,80 %** |

- **% crudo:** la ganancia de las ventas sobre el capital que opera. Es positivo todos los meses, porque el bot nunca vende con pérdida.
- **% neto:** el crudo menos las atrapadas y el cambio en lo no realizado. Es negativo en el 30 % de los meses, los de caída fuerte.
- **En dinero**, el crudo son unos 10 USDT al mes, sobre un capital de ~230. El detalle mes a mes está en `b1_mensual.csv`.

### 7. Lotes de 3 ciclos (02/11)

- **BTC contra el DCA puro**: −1,20 % de mediana. Gana en el 6 % de los calendarios: en el 24 % en 2021-2023 y en el 3 % en 2024-2026. Su placebo da −0,53 % en el percentil 90.
- **Contra la regla v0.4**: es casi igual en todo el período (−1,20 % contra −1,30 %). Pero en 2024-2026 es peor: −1,99 % contra +0,23 %.
- **Atrapadas**: medidas contra el día del depósito, −2,1 % de BTC.
- **Neto del ciclo con el corte del día 3 del real** (`--mensual 3`, 50 calendarios, 3.350 ciclos): medio +0,68 %, mediano +1,65 %, con correlación 0,77 con BTC.

| BTC en el ciclo | neto mediano | ciclos con neto ≥ 0 |
|---|---|---|
| cae más de 5 % | −9,8 % | 5 % |
| entre −5 % y +5 % | +1,1 % | 61 % |
| sube más de 5 % | +9,6 % | 97 % |

## Conclusiones

1. **Ninguna variante le gana al DCA puro en BTC.** Lo más cerca es 1 ciclo por lote (−0,65 %). La regla en prod da −1,30 %.
2. **El trading deja algo de USDT** (+150 a +400 en 6 años con depósitos de ~500/mes), pero esperar para comprar BTC cuesta lo mismo o más.
3. **Las atrapadas se miden contra el día del depósito**, no contra el promedio del DCA. En la 1.ª compra cuestan lo mismo que el DCA; lo que cuesta es el dinero que vuelve a entrar después de varios ciclos.
4. **Ni el momento de entrar ni el filtro de tendencia mueven el resultado** más allá de ±1 %. Lo mismo dieron las compras semanales y el Modo Acumulación.
5. **Si algún día se cambia la regla del real**, el candidato es 1 ciclo por lote, sin filtro. Cambiarla exige archivar `archivos/btc_rangos/real/` y reiniciar los hitos.
6. **El 02/11 el usuario eligió 3 ciclos.** Su motivo es operativo: no depende de depositar el día 3. En BTC da casi lo mismo que la regla v0.4 en todo el período y peor en 2024-2026.

## Grupos de slots (09/11/2026)

El usuario tenía los 3 slots abiertos a ~−7 % sin atrapar y quería depositar 500. Con los lotes de 3 ciclos (`b3`), ese depósito espera detrás de los slots abiertos. Se probaron cinco reglas para que el dinero no espere, cada una fijada antes de correrla (el detalle está en el docstring de `scripts/btc_rangos_lotes_sim.py`, `--variantes b3,gp3,gpi3,gc3,gr3,grinf`). Es la misma grilla de 200 calendarios, y el criterio fue que le ganara a `b3` en el mismo calendario, en 2021-2023 y en 2024-2026.

| Variante | Regla | BTC contra el DCA | Contra `b3` (pareado) | USDT quieto | Decide |
|---|---|---|---|---|---|
| `b3` | lotes de 3 ciclos | −1,20 % | — | 25 % | — |
| `gp3` | un grupo nuevo por depósito, con 1 compra por día compartida | −1,82 % | −0,55 pp | 54 % | no |
| `gpi3` | lo mismo, con 1 compra por día por grupo | −1,86 % | −0,62 pp | 40 % | no |
| `gc3` | cascada A → B → C…, sin reemplazar atrapados | −2,91 % | −1,67 pp | 8 % | no (hasta 98 atrapados a la vez) |
| **`gr3`** | **A + B como máximo, con reemplazo; con los dos atrapados, el grupo más barato pasa a holding** | **−1,12 %** | **+0,11 pp** (−0,04 / +0,09) | 21 % | empata; **elegida por el usuario** |
| `grinf` | `gr3` sin límite de ciclos (el capital crece con la ganancia) | −9,15 % | −7,95 pp | 9 % | no |

Lo que dejó el día:
1. **Cuanto más dinero pasa por compra → TP, peor contra el DCA.** La cascada hace 3.216 operaciones contra 538 y queda última. Cada venta al TP convierte BTC en USDT por ~1,5 %, y recomprar con BTC en suba da menos BTC.
2. **El límite de 3 ciclos protege el BTC.** Sin él (`grinf`), el bot llega a tener el 64 % de lo depositado y los slots crecen hasta 6.638 USDT. Los atrapados suman 19.429, que los depósitos no cubren.
3. **El capital que opera no crece con `gr3` ni con `b3`.** Se queda en ~300-900 USDT, más o menos los depósitos de 1-2 meses. La ganancia reinvertida se va a holding con los atrapados.
4. **Lo que hace el bot solo** (`gr3`, 200 + 500/mes, 4 años, tres ventanas): realiza +1.212 a +1.616 USDT y pierde 937 a 1.506 en atrapados. El neto queda entre −207 y +234 USDT. Arrancando con 200 y sin depósitos, en 4 años llega a ~590, contra ~886 de comprar BTC y guardarlo.
5. **`gr3` en el real usa la misma clase que la simulación** (`MotorAB`): las 1.500 corridas dan idénticas.

## Diagnóstico y capital objetivo (10/11/2026)

El usuario pidió una mejor manera de gestionar el dinero atrapado y el dinero nuevo. Definió el objetivo como **más ingreso en USDT**, con el depósito esperando la señal y el atrapado esperando un depósito, como hoy.

### Diagnóstico (exploratorio, 40 calendarios, 2021-2026, corrido en memoria)

| Variante | Capital que opera | Ingreso neto | Tasa anual | BTC contra el DCA | Patrimonio contra el DCA |
|---|---|---|---|---|---|
| `b3` | 742 | +295 | 6,6 % | −1,10 % | −755 |
| `b3` con costos en cero | — | — | — | **+0,03 %** | — |
| `gr3` | 597 | +290 | 8,4 % | −1,06 % | −709 |
| 6 ciclos | 1.657 | +666 | 7,1 % | −2,58 % | −1.677 |
| `b3`, TP 0,25 R | 339 | −68 | −3,6 % | −1,05 % | −697 |
| `b3`, TP 0,5 R | 560 | +56 | 1,7 % | −1,44 % | −993 |
| `b3`, atrapado a −5 % o 10 días | 628 | +231 | 6,2 % | −0,97 % | −725 |
| `b3`, atrapado a −20 % o 90 días | 1.170 | +188 | 3,1 % | −1,71 % | −1.211 |
| `b3`, compra sin esperar la señal | — | — | — | −1,53 % | — |

- **La brecha contra el DCA son los costos.** Con comisión y slippage en cero, `b3` empata con el DCA. El bot no tiene ventaja bruta en BTC; paga ~230 USDT de comisión en 6 años, más el slippage.
- **La tasa de ingreso neto es casi fija: 6-8 % anual sobre el capital que opera.** Entre variantes cambia cuánto capital queda en el bot, no lo que rinde.
- **Cada USDT de ingreso neto viene con ~2,5 USDT menos de patrimonio contra el DCA**, al precio final.
- **El ruteo no importa.** Reemplazar un atrapado es un cambio de etiqueta: el patrimonio no cambia en ese instante.
- **No sirven para el ingreso**: un TP más chico (los costos se lo comen), atrapar antes o después, ni comprar sin esperar la señal (−0,84 pp de BTC contra `b3`, pareado: la señal sí aporta algo).

### Capital objetivo `gk` (200 calendarios, protocolo fijado antes de correr): no pasa

La regla: capital de trabajo fijo K en 3 slots y el 4.º, sin límite de ciclos. El depósito cubre atrapados, completa el capital hasta K y el resto compra BTC directo. La ganancia sobre K sale a una caja de ingreso en USDT que no opera. El detalle y los criterios están en el docstring de `scripts/btc_rangos_lotes_sim.py` (`--variantes gr3,gk300,gk600,gk1200`).

| Variante | Capital | Ingreso neto | Tasa anual | BTC contra el DCA | Costo por USDT de ingreso | Ingreso pagado en USDT | Peores 12 meses |
|---|---|---|---|---|---|---|---|
| `gr3` | 610 | +263 | 7,5 % | −1,12 % (−748) | 2,85 | — | −461 |
| `gk300` | 316 | +142 | 7,8 % | −2,15 % (−1.452) | 10,25 | 1.141 | −249 |
| `gk600` | 679 | +283 | 7,2 % | −3,63 % (−2.475) | 8,76 | 1.946 | −538 |
| `gk1200` | 1.579 | +748 | 8,2 % | −5,86 % (−3.993) | 5,34 | 2.889 | −1.193 |

- **`gk600` contra `gr3`, mismo calendario**: +55 USDT de ingreso neto en 6 años (+47 en 2021-2023 y +20 en 2024-2026, con p10/p90 de −270 / +408). Es un empate. Pasa los criterios 1 y 4; falla el 2 (costo 8,76 contra 2,85) y el 3 (no supera el p90 de su placebo, +289).
- **La tasa no cambió**: 7-8 % anual, igual que `gr3`. Confirma el diagnóstico: más ingreso sólo sale de más capital.
- **Por qué cuesta más BTC**: la caja de ingreso queda en USDT (1.946 con K = 600) y los atrapados los sigue pagando el depósito. Ese USDT no participa de la suba de BTC. El ingreso pagado es la ganancia bruta, no el neto: el neto es +283.
- **Lo que sí logra**: como máximo 3 atrapados a la vez (contra 6), el capital se queda en K y el depósito no espera.
- **Corrección durante el día**: la primera corrida dejaba crecer el capital (un atrapado que vendía solo a su TP volvía al capital ya completado) y llegaba a 1.300-3.400 en vez de K. Se corrigió para cumplir la regla ya fijada y se volvió a correr; los números de arriba son los corregidos.

**Conclusión**: no hay una regla de gestión de atrapados o de dinero nuevo que suba la tasa de ingreso. La perilla es cuánto capital opera, y cada nivel tiene su costo en BTC. El real sigue con `gr3`.
