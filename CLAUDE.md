# TRobot — Guía rápida

**Desde el 22/10/2026 el foco es un bot de BTC por rangos en BingX spot.** Las reglas están en [docs/reglas_bot_btc.md](docs/reglas_bot_btc.md) (v0.1). El plan tiene cuatro fases: archivar, datos, backtest como puerta de decisión, y live sólo si el backtest pasa.

**Objetivo (corregido por el usuario el 11/11/2026):** el bot no compite con el DCA. Es un complemento del holding: tiene que generar USDT disponible cuando BTC está lateral. Se mide por el neto (ventas − atrapadas − latente) de los ciclos laterales y por no empeorar en los de caída; el BTC contra el DCA se informa y no decide. Con ese criterio, el 11/11 se simularon 16 variantes (freno de volatilidad, sólo lateral, perillas de entrada y TP, velas de 15 y 5 min, orden límite) y ninguna pasa: ver la sección del 11/11 de [docs/btc_rangos_lotes_informe.md](docs/btc_rangos_lotes_informe.md) (`scripts/btc_rangos_lotes_sim.py --regimen`).

## La versión anterior (archivada, no borrada)

El bot de 5 min multi-par sobre perpetuos se archivó porque no tiene edge medido.
- **Dónde quedó**: el tag `v1-bot-5m-final` y la rama `archivo/bot-5m`.
- **Su guía completa**: [docs/legado/CLAUDE_bot_5m.md](docs/legado/CLAUDE_bot_5m.md), con dos años de bugs, experimentos y lecciones.
- **El código sigue en el repo** (`pkg/monkey_bx.py`, `pkg/indicadores.py`, `pkg/backtesting.py`…), pero sus jobs no se registran.
- **Reactivarlo**: `"bot_5m": true` en `pkg/jobs.json` + restart.

## Estado de las fases

| Fase | Estado |
|---|---|
| 0. Archivar el bot de 5 min y apagar los experimentos | ✅ 22/10 |
| 1. Velas spot 1 h de BTC + reglas del exchange (mínimo, step, tick, retiro) | ✅ 22/10 — `scripts/btc_rangos_datos.py`, paridad Binance↔BingX ~0 bps |
| 2. Backtest contra DCA puro, con selección 2021-2023 y validación 2024-2026 intacta | ❌ 22/10 — **no viable**: v0.1 0 de 5 finalistas, no le gana al placebo; v0.2 (sólo en ventana COMPRA) 0 de 5. Ver [docs/btc_rangos_fase2_informe.md](docs/btc_rangos_fase2_informe.md) |
| 3. Bot en papel | 🟡 23/10 — **en papel desde el 23/10** con A · E4_0.5 · S4_0.75 · G4 y reposición parcial (`pkg/btc_rangos.py`, `pkg/btc_rangos.json`), elegido por el usuario aunque el backtest no pasa los criterios (ingreso realizado ~5 %/mes, neto ≈ 0 contra el DCA) |
| 4. Bot en real, 186,65 USDT | 🟢 **en real desde el 25/10/2026 00:01 UTC** (`pkg/btc_rangos_real.py`, `pkg/bingx_spot.py`, `pkg/btc_rangos_real.json`). El usuario prefirió no esperar meses de papel. **02/11: pasa a lotes de 3 ciclos** ("reponer sólo cuando hay dinero", `pkg/btc_rangos_lotes.py`), elegido por el usuario aunque en la simulación da −1,20 % contra el DCA. **09/11: pasa a dos grupos, A y B** (`MotorAB`, `"reglas": "lotes_ab"`; simulación `gr3`, que empata con los lotes de 3 ciclos), elegido por el usuario para poder depositar en cualquier momento; la primera corrida con el código nuevo migra el estado sola (respaldo en `real_lotes_<fecha>/`). Resultados del día en la sección "Grupos de slots" de [docs/btc_rangos_lotes_informe.md](docs/btc_rangos_lotes_informe.md). Hitos y criterios de cada versión: [docs/btc_rangos_real_hitos.md](docs/btc_rangos_real_hitos.md), con la bitácora al final; próximo: N0 (la migración a A y B) y N1 (el depósito de 500); veredicto el 03/06/2027. Tablero: `scripts/btc_rangos_hitos.py` |

Herramientas de la Fase 2: `pkg/btc_rangos_reglas.py` (señales), `pkg/btc_rangos_motor.py` (motor; el mismo que usaría el live), `scripts/btc_rangos_backtest.py` (grilla + validación + placebo, ~70 s) y `scripts/btc_acumulacion_backtest.py` (§13).

Lotes de ciclos y mejoras contra el DCA (27-28/10): `scripts/btc_rangos_lotes_sim.py`, informe en [docs/btc_rangos_lotes_informe.md](docs/btc_rangos_lotes_informe.md). 0 de 8 variantes le ganan al DCA; la mejor es 1 ciclo por lote (−0,65 %). El 02/11 se agregó 3 ciclos (−1,20 %; `--mensual 3` da el neto esperado por ciclo según BTC) y el usuario lo eligió para el real.

## Qué corre en el server

Los jobs se encienden en `pkg/jobs.json`. Cambiar un flag = editar + restart. Si el archivo falta, valen los defaults de `main.py`, con el bot de 5 min apagado.

| Job | Estado | Módulo |
|---|---|---|
| **Bot BTC por rangos en REAL** | **activo desde el 25/10**, :01 cada hora, antes del papel (se apaga con `btc_rangos_real` en jobs.json o `enabled` en `pkg/btc_rangos_real.json`) | `pkg/btc_rangos_real.py` — estado en `archivos/btc_rangos/real/`. Ver abajo |
| **Bot BTC por rangos en papel** | activo, :01 cada hora | `pkg/btc_rangos.py` — estado en `archivos/btc_rangos/papel/`. Sombra del real desde el 25/10, con el mismo capital (186,65); con lotes, aplica los depósitos que el real anota en `real/depositos.csv`. Registra cada compra una hora después que el real: simula el fill en la apertura de la vela siguiente y lo ve recién cuando esa vela cierra |
| **Dos experimentos en papel** (lotes de 1 ciclo y v0.4) | activo desde el 02/11, :01, sin Telegram (`btc_rangos_experimentos` en jobs.json) | `pkg/btc_rangos_experimentos.py`, `pkg/btc_rangos_v04.py`, configs `pkg/btc_rangos_exp_{b1,v04}.json` — estado en `archivos/btc_rangos/exp_{b1,v04}/`. Mismo punto de partida y mismos depósitos que el real; comparación en la sección 4 de `scripts/btc_rangos_hitos.py` (`--json` para el tablero web). Se revisan el 30/11 sin cambiar el real |
| Resumen diario (BTC + S&P + Dow) | activo | `pkg/daily_digest.py` |
| Alerta de ventana de compra/venta de BTC | activo | `pkg/btc_alertas.py` (su gate `alerta_ventana` está en `pkg/btc_bots.json`) |
| Bot de 5 min multi-par | apagado | `pkg/monkey_bx.py` y compañía |
| Cuatro bots BTC en papel | apagado | `pkg/btc_bots.py` |
| Momentum entre pares en papel | apagado | `pkg/paper_momentum.py` |
| Monitor de funding | apagado | `pkg/funding_monitor.py` |

```bash
ssh -i ~/Documents/proyectos/ls_keys/trobot4.pem ubuntu@98.81.217.194
# sudo systemctl {status|restart|stop|start} trobot · journalctl -u trobot -f · ~/TRobot (branch main)
```

- **Deploy**: hacer push a `origin/codex/nuevo-bot-estrategia`; en prod, `git fetch && git merge origin/codex/nuevo-bot-estrategia --no-edit` + `sudo systemctl restart trobot`.
- **Consultar el exchange desde prod**: las claves vienen del `EnvironmentFile`, así que hay que cargarlas: `sudo bash -c 'set -a; . /etc/default/trobot; set +a; cd /home/ubuntu/TRobot && PYTHONPATH=. env/bin/python3 ...'`. Exigir siempre `code == 0`: sin claves el API devuelve un error que se confunde con "no hay nada".
- **Bot real (BingX spot)**:
  - **Clave propia**: `TROBOT_BINGX_SPOT_APIKEY` / `TROBOT_BINGX_SPOT_SECRETKEY` en `/etc/default/trobot`, con trading spot, sin retiro y con whitelist de la IP. Sin ella no opera: nunca usa la clave de perpetuos (que sale de AWS Secrets Manager).
  - **Cómo opera**: compra a mercado en el :01 y deja una venta LÍMITE al TP en el exchange, que se reemplaza cuando cambia el R. El orden de los pasos es el mismo que `MotorLotes.vela`: atrapados y señal al cierre de la vela → corte contable del día 3 → compra de holding → depósitos → 4.º slot → compras.
  - **Depósitos (lotes)**: cada hora, el USDT de spot que excede la contabilidad del bot más `usdt_ajeno` es un depósito, desde `min_deposito_usdt` y con tope `dca_maximo_usdt` por depósito. Si cubre a un atrapado, el bot cancela su venta y el BTC queda como holding. Se anota en `depositos.csv`. **Todo USDT que aparece en spot es del bot.**
  - **Retiro a la wallet fría**: lo hace el usuario a mano. El bot avisa (`btc_real_retiro`) cuando el holding en spot llega a 0,005 BTC con la comisión ≤ 1 %, o la última semana del trimestre (regla en la sección 7 de `docs/reglas_bot_btc.md`). Después de un retiro, BTC libre = holding − retirado.
  - **Pausa**: frena sólo las compras. Se levanta borrando `pausa` en `estado.json` después de revisar. `pausar_entradas: true` en la config la fuerza a mano.
  - **Prueba de humo** antes de la primera orden: `scripts/btc_rangos_real_humo.py` (compra límite al 50 % del precio y la cancela).
- **Servidor**: t3.micro con 914 MB. Los backtests y los barridos se corren **siempre en el Mac**.

## Qué se recicla del bot anterior

- **Firma de requests de BingX**: `get_sign` y `send_request` en `pkg/bingx.py`. Sirven igual para los endpoints spot, que todavía no están implementados.
- **Credenciales**: `pkg/credentials.py`. Ojo: importar `pkg` arrastra las credenciales y `monkey_bx`. Los scripts de laboratorio cargan sus módulos por ruta.
- **Avisos**:
  - `pkg/lifecycle_events.emit_lifecycle_event(categoria, severidad, mensaje_md=...)`, usando `escapar_md` para los valores.
  - Cada categoría nueva va a los mapas de `pkg/telegram_alerts.py`; si no, recibe el cooldown por defecto de 900 s.
- **Indicadores**: `pkg/ta_shared.py` (ema, rsi, atr, adx).
- **Reglas de BTC**: `pkg/btc_reglas.py`.
- **Lector de zips de Binance**: `_leer_velas` en `scripts/btc_lab_temporalidades.py`.
- **Estado atómico**: `_guardar_estado` y `velas_cerradas` en `pkg/btc_bots.py`.
- **Datos**:
  - `archivos/btc/binance_1d/`: spot diario, 2017-2026.
  - `archivos/btc/binance_1h/`: **perpetuo** 1 h, 2020-2026.
  - El spot 1 h todavía hay que bajarlo.

## Lecciones que se heredan (detalle en el legado y en la memoria)

1. **Protocolo antes de mirar**: las reglas y las ventanas se fijan antes de correr. Se elige en un tramo y se valida en otro que no participó. Lo contrario terminó siempre en sobreajuste: el #1 del entrenamiento pasó 0 de 25 veces.
2. **Mes a mes, no ventanas acumuladas**: si un solo mes o un solo factor explica más del 50 % de la ganancia, es una alarma, no una conclusión.
3. **Placebo**: una regla que nunca vende con pérdida da un winrate alto por construcción. La señal de entrada tiene que ganarle a entrar al azar.
4. **La fuente de verdad es el exchange**: los fills se confirman con el estado de la orden, no con lo que el bot infiere.
5. **Los bugs viven en los bordes con el mundo real**:
   - los ids que vuelven float de un CSV;
   - el `NaN` que viene de un campo vacío;
   - un error de lectura que se toma como "vacío";
   - el reloj del server.
   Los tests tienen que pasar por el ciclo guardar → leer y por respuestas reales del exchange.
6. **Nada de valores por defecto en las reglas de contrato** (tick, step, mínimo): el tick por defecto envenenó meses de backtest.
7. **Contrastar contra un cálculo independiente**, no contra lo que el bot escribió.
