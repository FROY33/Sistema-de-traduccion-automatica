# Guía para ejecutar el issue 010 (noche 1)

Estado al 2026-12-01: los issues 006 y 008 están cerrados (`issues/done/`) y el corte real de Colab ya se probó (`issues/done/006-ejecutor-en-colab-o-azure.md`, sección *Prueba de corte real en Colab*), así que el 010 puede empezar.

**Cambio de commit (2026-12-01):** la noche 1 pasa de `3d189af` a `8b96ca9`. El código de la búsqueda es el mismo (la única diferencia en `traduccion/busqueda.py` es un retardo opcional para pruebas que no se activa); a cambio, todas las cuentas de Colab usan el notebook de `main` tal cual, que ya trae el `COMMIT`, `APTITUD = "real"` y `PRESUPUESTO_TOKENS = "real"`: solo hay que cambiar `FRAGMENTO`.

## Qué se corre y quién

| Quién | Qué | Dónde | Duración estimada |
|---|---|---|---|
| **P1** | MMAS (semilla 0, 40 evaluaciones) y luego la configuración por defecto (semilla 0) | RTX 4060 | MMAS ≈ 1 h 45 min a 2 h; defecto ≈ 2–3 min |
| **P2** | Búsqueda aleatoria, **fragmento 1 de 3** (14 evaluaciones) | Colab T4 | ≈ 35–60 min |
| **P3** | Búsqueda aleatoria, **fragmento 2 de 3** (13 evaluaciones) | Colab T4 | ≈ 35–60 min |
| **P4** | Búsqueda aleatoria, **fragmento 3 de 3** (13 evaluaciones) | Colab T4 | ≈ 35–60 min |
| **P2** | Fusión de los 3 fragmentos | Colab | 5 min, al final |
| **P1** | Cierre del issue 010 | Local | 15 min, al final |

**Todos usan el mismo commit:** `8b96ca9a595a6bdda16d3d5acda06da29dae3317`.
La fusión rechaza resultados con commit distinto, así que nadie debe usar otro. Todos los comandos de la noche 1 usan el presupuesto `real` (≈2 épocas) y escriben en `resultados/`, nunca en `resultados_piloto/`.

**Orden:** P1, P2, P3 y P4 arrancan al mismo tiempo. P2 fusiona cuando los tres fragmentos estén en Drive. P1 cierra el issue con la fusión hecha.

Si algo sale distinto de lo que dice aquí, **para**, copia el error completo y mándalo al grupo. Nadie cambia código esta noche.

---

## P1: MMAS y línea base en la RTX 4060

Laptop **conectada a la corriente**, modo *Máximo rendimiento*, suspensión en *Nunca*, y sin juegos, video ni OBS abiertos. No uses la GPU para nada más mientras corre (ni `pytest`).

### P1-1. Fijar el commit

```powershell
git fetch
```

```powershell
git checkout --detach 8b96ca9a595a6bdda16d3d5acda06da29dae3317
```

```powershell
.venv\Scripts\Activate.ps1
```

Comprueba que el commit es el correcto y que no hay cambios sin confirmar:

```powershell
git rev-parse HEAD
```

```powershell
git status --porcelain --untracked-files=no
```

El primero debe imprimir `8b96ca9…`; el segundo no debe imprimir nada. (Quedar en un commit fijo, fuera de `main`, es lo esperado: más adelante vuelves con `git checkout main`.)

### P1-2. Verificar que no hay resultados viejos

La caché reanuda en lugar de evaluar. Si queda algo en `resultados\en-la\real`, MMAS no evaluaría nada nuevo:

```powershell
Get-ChildItem resultados\en-la\real -ErrorAction SilentlyContinue
```

Debe salir vacío o dar error de ruta inexistente. Si hay archivos, muévelos fuera de `resultados\` antes de seguir. Verifica también el entorno:

```powershell
python evaluar.py --verificar
```

Debe terminar con `Entorno listo.`

### P1-3. Lanzar MMAS y después la línea base

Los dos comandos, uno tras otro, en la misma terminal (el segundo arranca cuando termina el primero):

```powershell
python buscar.py --metodo mmas --semilla 0 --par en-la --aptitud real; python buscar.py --metodo defecto --semilla 0 --par en-la --aptitud real
```

**No** pases `--presupuesto-tokens` ni `--salida`: así se usa el presupuesto `real` y los resultados van a `resultados/`. Debe imprimir `Presupuesto de tokens por evaluación: real | resultados en: resultados`; si dice `resultados_piloto`, para y revisa.

Cada ~15 s imprime el progreso de la evaluación en curso. No toques la computadora.

### P1-4. Seguimiento (cada 20–30 min)

Cuántas evaluaciones lleva MMAS (debe llegar a 40):

```powershell
python -c "import json; d=json.load(open('resultados/en-la/real/cache_aptitud.json',encoding='utf-8'))['resultados']; print(len(d), 'evaluaciones; estados:', sorted({r['estado'] for r in d.values()}))"
```

Si el proceso se corta (apagón, cierre de terminal, hibernación): repite **exactamente** el mismo comando. Continúa desde la caché sin repetir evaluaciones. Al final de MMAS debe decir `Evaluaciones nuevas de la corrida: 40`.

Si aparece `sin_memoria` o `rechazado_parametros` en algún resultado, no pasa nada (aptitud 0, queda registrado); anótalo.

### P1-5. Al terminar

MMAS debe terminar con `Mejor configuración (...)` y el defecto con `Configuración por defecto (...)`. Comprueba que existen:

```powershell
Get-ChildItem resultados\en-la\real
```

Deben estar `cache_aptitud.json`, `feromona_mmas_semilla0.json` y `defecto_semilla0.json`.

**Anota** (para el cierre): aptitud de la mejor de MMAS y su configuración, aptitud del defecto, tiempo total de MMAS, y cuántas evaluaciones no tuvieron estado `ok`.

### P1-6. Subir a Drive

Copia los tres archivos de `resultados\en-la\real\` a la carpeta compartida de Drive, en `resultados/en-la/real/` (crea las subcarpetas `en-la` y `real` si no existen; si el ejecutor ya creó `resultados/`, úsala). Comprueba en Drive que los tres archivos están y que no los pisaste con otros.

### P1-7. Cierre del 010 (cuando P2 avise que la fusión está hecha)

Ver la sección **Cierre del issue 010** al final.

---

## P2: fragmento 1 de 3 y fusión

### P2-1. Preparar Colab

1. Abre el notebook de `main` (ya trae el `COMMIT` de la noche):
   https://colab.research.google.com/github/Jeffreyrvs/Sistema-de-traducci-n-autom-tica/blob/main/notebooks/ejecutor_colab.ipynb
2. *Entorno de ejecución → Cambiar tipo de entorno → GPU T4*.
3. Confirma que tienes en tu "Mi unidad" el acceso directo a la carpeta compartida.

### P2-2. Configuración

Edita **solo** `FRAGMENTO` en la celda de configuración (la primera de código); el resto ya viene así. Comprueba que estos son los valores:

```python
COMMIT = "8b96ca9a595a6bdda16d3d5acda06da29dae3317"
TAREA = "busqueda"
METODO = "aleatoria"
PAR = "en-la"
SEMILLA = 0
FRAGMENTO, FRAGMENTOS = 1, 3
APTITUD = "real"
PRESUPUESTO_TOKENS = "real"
PRESUPUESTO_EVALUACIONES = None
PRUEBA_CORTE = None
INSTALAR_DEPENDENCIAS = True
```

No cambies `ID_CARPETA_DRIVE`, `URL_REPO` ni `HUELLA_ESPERADA`.

### P2-3. Ejecutar

*Entorno de ejecución → Ejecutar todas*. Mantén la pestaña abierta (Colab desconecta por inactividad). Debes ver:

- `Repositorio en 8b96ca9… (sin cambios sin confirmar)`.
- `Artefactos verificados` con `md5_tokenizador e5bc5e38…`, `md5_datos b23bd160…` y `bytes_datos 82268900`.
- `Presupuesto de tokens por evaluación: real | resultados en: …/resultados`. Si dice `resultados_piloto`, para: `PRESUPUESTO_TOKENS` no está en `"real"`.
- Líneas de progreso de entrenamiento cada ~15 s.

Si Colab corta la sesión, vuelve a ejecutar todo con la misma configuración: continúa sin repetir evaluaciones.

### P2-4. Qué debe decir al terminar

- `Fragmento 1 de 3 | presupuesto total: 40`.
- `Evaluaciones del fragmento: 14` (el fragmento 1 es el que tiene 14; los otros dos, 13).
- La última celda muestra la huella con `Tesla T4` y el commit `8b96ca9…`.

Avisa al grupo cuando termines. Anota el número de evaluaciones nuevas, el tiempo y si hubo estados distintos de `ok`.

### P2-5. Fusión de los 3 fragmentos (cuando P3 y P4 avisen)

Comprueba en Drive que existen estos tres archivos en `resultados/en-la/real/`:

- `aleatoria_semilla0_fragmento1de3.json`
- `aleatoria_semilla0_fragmento2de3.json`
- `aleatoria_semilla0_fragmento3de3.json`

En una celda nueva del notebook (debajo de las de configuración, después de ejecutar las anteriores para que existan `CARPETA_REPO` y `RUTAS`):

```python
!cd {CARPETA_REPO} && python fusionar.py "{RUTAS.resultados}/en-la/real/aleatoria_semilla0_fragmento*de3.json" --salida "{RUTAS.resultados}/en-la/real/aleatoria_semilla0.json"
```

Debe decir:

- `Archivos: 3 | resultados fusionados: 40`
- `Duplicados descartados: 0`
- Y **no** debe mostrar `ATENCIÓN`.

Si hay incoherencias de huella, no las ignores: copia la salida completa al grupo (la causa más probable es que alguien usó otro commit; ese fragmento hay que rehacerlo).

Imprime los 3 mejores candidatos aleatorios (para el cierre):

```python
!cd {CARPETA_REPO} && python -c "import json; r=json.load(open('{RUTAS.resultados}/en-la/real/aleatoria_semilla0.json',encoding='utf-8'))['resultados'].values(); [print(round(x['aptitud'],4), x['estado'], x['configuracion']) for x in sorted(r,key=lambda x:-x['aptitud'])[:3]]"
```

Pega al grupo la salida de la fusión y los 3 mejores. Si la fusión falla, el resultado fusionado no debe quedar a medias: `aleatoria_semilla0.json` es lo que usarán los issues 011 y 015.

---

## P3: fragmento 2 de 3

Igual que P2, con estas diferencias.

1. Abre el notebook de `main`:
   https://colab.research.google.com/github/Jeffreyrvs/Sistema-de-traducci-n-autom-tica/blob/main/notebooks/ejecutor_colab.ipynb
2. GPU T4, acceso directo a la carpeta compartida en tu Drive.
3. Configuración:

```python
COMMIT = "8b96ca9a595a6bdda16d3d5acda06da29dae3317"
TAREA = "busqueda"
METODO = "aleatoria"
PAR = "en-la"
SEMILLA = 0
FRAGMENTO, FRAGMENTOS = 2, 3
APTITUD = "real"
PRESUPUESTO_TOKENS = "real"
PRESUPUESTO_EVALUACIONES = None
PRUEBA_CORTE = None
INSTALAR_DEPENDENCIAS = True
```

4. *Ejecutar todas.* Al terminar debe decir `Fragmento 2 de 3` y `Evaluaciones del fragmento: 13`, con `Tesla T4` y el commit fijado en la huella.

El corte real de Colab ya se probó el 2026-12-01: esta noche **no** se corta a propósito y `PRUEBA_CORTE` se queda en `None`.

Avisa al grupo cuando termines.

---

## P4: fragmento 3 de 3

Igual que P2, con estas diferencias.

1. Abre el notebook de `main`:
   https://colab.research.google.com/github/Jeffreyrvs/Sistema-de-traducci-n-autom-tica/blob/main/notebooks/ejecutor_colab.ipynb
2. GPU T4, acceso directo a la carpeta compartida en tu Drive. **Es la primera vez que corres el ejecutor en tu cuenta**, así que revisa los primeros 5 minutos: si falla el acceso a Drive, la T4 o la verificación de huella, avisa de inmediato para que otro integrante corra tu fragmento (por cuenta se acordó esto en el cierre del 006).
3. Configuración:

```python
COMMIT = "8b96ca9a595a6bdda16d3d5acda06da29dae3317"
TAREA = "busqueda"
METODO = "aleatoria"
PAR = "en-la"
SEMILLA = 0
FRAGMENTO, FRAGMENTOS = 3, 3
APTITUD = "real"
PRESUPUESTO_TOKENS = "real"
PRESUPUESTO_EVALUACIONES = None
PRUEBA_CORTE = None
INSTALAR_DEPENDENCIAS = True
```

4. *Ejecutar todas.* Al terminar debe decir `Fragmento 3 de 3` y `Evaluaciones del fragmento: 13`, con `Tesla T4` y el commit fijado en la huella.

Avisa al grupo cuando termines.

---

## Cierre del issue 010 (P1, con la fusión de P2 ya hecha)

1. Vuelve a `main` y actualiza:

   ```powershell
   git checkout main
   ```

   ```powershell
   git pull
   ```

2. Baja de Drive `aleatoria_semilla0.json` (la fusión) a `resultados\en-la\real\` en tu máquina. Lo necesitas para el issue 011.

3. En `issues/010-noche-1-busquedas.md`, añade una sección `## Resultados de la noche 1 (fecha)` con:

   | Dato | Valor |
   |---|---|
   | Commit de la noche | MMAS y defecto (P1, 4060): `3d189afa298b20062a8ead9003fe2121dd8154b9`. Búsqueda aleatoria (3 fragmentos, Colab): `8b96ca9a595a6bdda16d3d5acda06da29dae3317`. Mismo código de búsqueda: la única diferencia en `traduccion/busqueda.py` es un retardo opcional de la aptitud falsa que no se activa. |
   | MMAS: evaluaciones nuevas / tiempo total / estados distintos de `ok` | 40 / 1 h 40 min / 1 (`rechazado_parametros`) |
   | MMAS: mejor aptitud y configuración | **0.195326**: `d_model` 512, `heads` 8, `capas_codificador` 4, `capas_decodificador` 5, `multiplicador_ffn` 4, `dropout` 0.3, `tasa_aprendizaje` 0.0005, `calentamiento` 500, `suavizado_etiquetas` 0.1 |
   | Defecto: aptitud | 0.117312 |
   | Fragmento 1 (P2): evaluaciones / GPU / tiempo | 14 / Tesla T4 / 22 min de evaluación (rehecho completo con `8b96ca9` el 2026-12-01; la corrida original con `3d189af` quedó fuera, ver notas) |
   | Fragmento 2 (P3): evaluaciones / GPU / tiempo | 13 / Tesla T4 / 26 min de evaluación |
   | Fragmento 3 (P4): evaluaciones / GPU / tiempo | 13 / Tesla T4 / 22 min de evaluación; 1 `rechazado_parametros` |
   | Fusión: archivos / resultados / duplicados / incoherencias | 3 / 40 / 0 / ninguna |
   | 3 mejores aleatorios (aptitud y configuración) | 1) **0.195336**: `d_model` 384, `heads` 8, cod. 4, dec. 5, FFN 4, `dropout` 0.1, LR 0.001, calent. 500, suav. 0.1 · 2) **0.193986**: `d_model` 384, `heads` 4, cod. 2, dec. 5, FFN 4, `dropout` 0.2, LR 0.0005, calent. 500, suav. 0.1 · 3) **0.184323**: `d_model` 512, `heads` 4, cod. 4, dec. 2, FFN 2, `dropout` 0.2, LR 0.0005, calent. 500, suav. 0.1 |
   | Cortes de Colab durante la noche (si hubo): fragmento / evaluaciones guardadas antes / nuevas después | Fragmento 2: **probable corte** (la ejecución registrada duró 17 min y sus evaluaciones suman 26 min; una sesión cortada no deja registro), reanudado sin repetir evaluaciones (13 en total, 0 duplicados en la fusión); P3 confirma cuántas había antes. Fragmentos 1 y 3: ninguno (las ejecuciones de 0 min del fragmento 1 son relanzamientos que lo encontraron completo en la caché). |

   **Notas de la noche 1:**

   - **MMAS frente a búsqueda aleatoria: empate técnico.** Mejor MMAS 0.195326, mejor aleatoria 0.195336 (diferencia −0.000010, MMAS − aleatoria). Ambas superan con claridad al defecto (0.117312, ≈ +0.078). Con aptitudes de 2 épocas, la diferencia entre las dos mejores no es significativa; la comparación que cuenta es la del entrenamiento completo y el bootstrap en prueba (issue 011).
   - **Cambio de commit:** el 2026-12-01 la guía pasó la noche de `3d189af` a `8b96ca9` cuando MMAS, el defecto y el fragmento 1 ya se habían corrido con `3d189af`. Como la fusión deja fuera los resultados con commit distinto, el fragmento 1 se rehízo con `8b96ca9` y los 3 fragmentos quedaron coherentes entre sí. MMAS y defecto no se fusionan con la búsqueda aleatoria, así que pueden quedar en `3d189af`.
   - **Copias de Drive:** la reescritura repetida del fragmento 1 dejó 13 archivos con el mismo nombre (versiones intermedias con 1 a 13 resultados); se movieron a `resultados_viejos/` en Drive y no entraron en la fusión.
   - Los 3 mejores aleatorios comparten `calentamiento` 500 y `suavizado_etiquetas` 0.1, igual que la mejor de MMAS.

4. Marca los criterios:
   - **MMAS completa 40 evaluaciones nuevas y su caché y registro de feromona están en Drive**, si P1-5 y P1-6 están hechos.
   - **La línea base por defecto está evaluada**, si existe `defecto_semilla0.json` en Drive.
   - **Los 3 fragmentos completan en conjunto 40 evaluaciones**, si la fusión dice 40 resultados.
   - **La fusión termina sin incoherencias de huella**, si no apareció `ATENCIÓN`.
   - **Se identifican la mejor de MMAS y los 3 mejores aleatorios**, con los datos de la tabla.

5. Mueve el issue y súbelo:

   ```powershell
   git mv issues/010-noche-1-busquedas.md issues/done/
   ```

   ```powershell
   git add issues
   ```

   ```powershell
   git commit -m "Issue 010: noche 1 completada"
   ```

   ```powershell
   git push
   ```

   No subas `resultados/` (está en `.gitignore`).

6. Avisa al grupo: la noche 1 terminó, y se pueden empezar el 011 (P1 en la 4060) y el 012 (P3, y P2 para el 011 en Colab).

## Después: qué sigue

- **Issue 011 (P1):** reevaluar en la 4060 los 3 mejores aleatorios con el presupuesto real y comparar con su aptitud en la T4 (la diferencia debería ser pequeña, ≈0.005 como en el piloto). Cada uno se evalúa con `evaluar.py --presupuesto real` pasando sus 9 hiperparámetros (`--d_model … --suavizado_etiquetas …`) y una `--salida` propia. Después se entrenan a convergencia el defecto, la mejor aleatoria y la mejor de MMAS con `entrenar_final.py` (ver README, sección 15) y se evalúan en prueba.
- **Issue 012 (P3):** modelos de griego en Colab. El notebook de `main` con el mismo `COMMIT` de la noche (`8b96ca9`, incluye la reanudación del entrenamiento) o uno posterior. Necesita `resultados/en-la/real/cache_aptitud.json` en Drive para transferir la mejor de MMAS.

---

## Si algo falla

| Síntoma | Qué hacer |
|---|---|
| MMAS dice `Evaluaciones nuevas en esta ejecución: 0` desde el principio | Quedó caché vieja en `resultados\en-la\real`. Muévela a otra carpeta y repite. |
| Los resultados salen en `resultados_piloto/` | Se pasó `--presupuesto-tokens` distinto de `real`. En Colab, `PRESUPUESTO_TOKENS` debe ser `"real"`. Borra lo escrito en `resultados_piloto/` y repite. |
| `El repositorio está en …, pero el commit fijado es …` en Colab | El `COMMIT` de la primera celda no es el de esta guía. |
| `La huella de los artefactos … no coincide` | No se usa un artefacto distinto del del issue 001: no sigas, avisa al grupo. |
| `No hay GPU` en Colab | *Entorno de ejecución → Cambiar tipo de entorno → GPU T4* y ejecutar todo otra vez. Si no hay T4 disponible, espera o usa otra cuenta. |
| La sesión de Colab se corta | Vuelve a ejecutar todo con la misma configuración: continúa sin repetir evaluaciones. |
| La fusión muestra `ATENCIÓN` | Copia la salida completa al grupo. El fragmento con huella distinta se rehace con el commit correcto (borra su JSON de Drive primero). |
| `sin_memoria` en algún candidato | Es válido (queda con aptitud 0). Anótalo en la tabla. |
| Cualquier otro error en rojo | Copia **todo** el texto y mándalo al grupo. |
