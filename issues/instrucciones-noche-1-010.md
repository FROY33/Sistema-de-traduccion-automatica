# Guía para ejecutar el issue 010 (noche 1)

Estado al 2026-11-30: los issues 006 y 008 están cerrados (`issues/done/`), así que el 010 puede empezar. Lo único pendiente del 006 es el corte real de Colab; no bloquea y se prueba de forma natural durante esta noche (ver P3).

## Qué se corre y quién

| Quién | Qué | Dónde | Duración estimada |
|---|---|---|---|
| **P1** | MMAS (semilla 0, 40 evaluaciones) y luego la configuración por defecto (semilla 0) | RTX 4060 | MMAS ≈ 1 h 45 min a 2 h; defecto ≈ 2–3 min |
| **P2** | Búsqueda aleatoria, **fragmento 1 de 3** (14 evaluaciones) | Colab T4 | ≈ 35–60 min |
| **P3** | Búsqueda aleatoria, **fragmento 2 de 3** (13 evaluaciones) | Colab T4 | ≈ 35–60 min |
| **P4** | Búsqueda aleatoria, **fragmento 3 de 3** (13 evaluaciones) | Colab T4 | ≈ 35–60 min |
| **P2** | Fusión de los 3 fragmentos | Colab | 5 min, al final |
| **P1** | Cierre del issue 010 | Local | 15 min, al final |

**Todos usan el mismo commit:** `3d189afa298b20062a8ead9003fe2121dd8154b9`.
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
git checkout --detach 3d189afa298b20062a8ead9003fe2121dd8154b9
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

El primero debe imprimir `3d189af…`; el segundo no debe imprimir nada. (Estar en un commit antiguo es lo esperado: más adelante vuelves con `git checkout main`.)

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

1. Abre el notebook **de ese commit**, no el de `main`:
   https://colab.research.google.com/github/Jeffreyrvs/Sistema-de-traducci-n-autom-tica/blob/3d189afa298b20062a8ead9003fe2121dd8154b9/notebooks/ejecutor_colab.ipynb
2. *Entorno de ejecución → Cambiar tipo de entorno → GPU T4*.
3. Confirma que tienes en tu "Mi unidad" el acceso directo a la carpeta compartida.

### P2-2. Configuración

Edita **solo** la celda de configuración (la primera de código). Estos son los valores que deben quedar:

```python
COMMIT = "3d189afa298b20062a8ead9003fe2121dd8154b9"
TAREA = "busqueda"            # si esta variable no existe en ese commit, ignórala
METODO = "aleatoria"
PAR = "en-la"
SEMILLA = 0
FRAGMENTO, FRAGMENTOS = 1, 3
APTITUD = "real"
PRESUPUESTO_TOKENS = "real"
PRESUPUESTO_EVALUACIONES = None
INSTALAR_DEPENDENCIAS = True
```

No cambies `ID_CARPETA_DRIVE`, `URL_REPO` ni `HUELLA_ESPERADA`.

### P2-3. Ejecutar

*Entorno de ejecución → Ejecutar todas*. Mantén la pestaña abierta (Colab desconecta por inactividad). Debes ver:

- `Repositorio en 3d189af… (sin cambios sin confirmar)`.
- `Artefactos verificados` con `md5_tokenizador e5bc5e38…`, `md5_datos b23bd160…` y `bytes_datos 82268900`.
- `Presupuesto de tokens por evaluación: real | resultados en: …/resultados`. Si dice `resultados_piloto`, para: `PRESUPUESTO_TOKENS` no está en `"real"`.
- Líneas de progreso de entrenamiento cada ~15 s.

Si Colab corta la sesión, vuelve a ejecutar todo con la misma configuración: continúa sin repetir evaluaciones.

### P2-4. Qué debe decir al terminar

- `Fragmento 1 de 3 | presupuesto total: 40`.
- `Evaluaciones del fragmento: 14` (el fragmento 1 es el que tiene 14; los otros dos, 13).
- La última celda muestra la huella con `Tesla T4` y el commit `3d189af…`.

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

1. Abre el notebook **de ese commit**:
   https://colab.research.google.com/github/Jeffreyrvs/Sistema-de-traducci-n-autom-tica/blob/3d189afa298b20062a8ead9003fe2121dd8154b9/notebooks/ejecutor_colab.ipynb
2. GPU T4, acceso directo a la carpeta compartida en tu Drive.
3. Configuración:

```python
COMMIT = "3d189afa298b20062a8ead9003fe2121dd8154b9"
TAREA = "busqueda"            # si esta variable no existe en ese commit, ignórala
METODO = "aleatoria"
PAR = "en-la"
SEMILLA = 0
FRAGMENTO, FRAGMENTOS = 2, 3
APTITUD = "real"
PRESUPUESTO_TOKENS = "real"
PRESUPUESTO_EVALUACIONES = None
INSTALAR_DEPENDENCIAS = True
```

4. *Ejecutar todas.* Al terminar debe decir `Fragmento 2 de 3` y `Evaluaciones del fragmento: 13`, con `Tesla T4` y el commit fijado en la huella.

### Opcional: prueba del corte real de Colab (pendiente del 006 y del 008)

Esta es la prueba que quedó pendiente; esta noche sí se puede hacer bien, porque con el presupuesto real la celda imprime el progreso cada ~15 s:

1. Con el notebook corriendo, espera a que termine la **primera** evaluación y empiece la segunda (el progreso vuelve a `tokens … (1 %)` o similar, y en Drive ya existe `aleatoria_semilla0_fragmento2de3.json`).
2. *Entorno de ejecución → Desconectar y borrar entorno de ejecución.*
3. Vuelve a conectar y *Ejecutar todas* **sin cambiar nada**.
4. Al final debe decir `Evaluaciones del fragmento: 13 | nuevas en esta ejecución: 12` (13 menos las ya guardadas, normalmente 1 o 2 menos que el total) y terminar con las 13 guardadas.

Anota el resultado (cuántas evaluaciones había guardadas antes del corte y cuántas "nuevas en esta ejecución") en la línea *Reanudación tras un corte real de Colab* del issue 008 y en el 010. Si el corte llega cuando el fragmento ya terminó, no sirve como prueba; no importa, el fragmento queda completo igualmente.

No hagas la prueba si vas justo de tiempo: pierdes lo que llevara la evaluación en curso.

Avisa al grupo cuando termines.

---

## P4: fragmento 3 de 3

Igual que P2, con estas diferencias.

1. Abre el notebook **de ese commit**:
   https://colab.research.google.com/github/Jeffreyrvs/Sistema-de-traducci-n-autom-tica/blob/3d189afa298b20062a8ead9003fe2121dd8154b9/notebooks/ejecutor_colab.ipynb
2. GPU T4, acceso directo a la carpeta compartida en tu Drive. **Es la primera vez que corres el ejecutor en tu cuenta**, así que revisa los primeros 5 minutos: si falla el acceso a Drive, la T4 o la verificación de huella, avisa de inmediato para que otro integrante corra tu fragmento (por cuenta se acordó esto en el cierre del 006).
3. Configuración:

```python
COMMIT = "3d189afa298b20062a8ead9003fe2121dd8154b9"
TAREA = "busqueda"            # si esta variable no existe en ese commit, ignórala
METODO = "aleatoria"
PAR = "en-la"
SEMILLA = 0
FRAGMENTO, FRAGMENTOS = 3, 3
APTITUD = "real"
PRESUPUESTO_TOKENS = "real"
PRESUPUESTO_EVALUACIONES = None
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
   | Commit de la noche | `3d189afa298b20062a8ead9003fe2121dd8154b9` |
   | MMAS: evaluaciones nuevas / tiempo total / estados distintos de `ok` | 40 / 1h 40 min / 0 |
   | MMAS: mejor aptitud y configuración | Mejor configuración (0.1953): {'d_model': 512, 'heads': 8, 'capas_codificador': 4, 'capas_decodificador': 5, 'multiplicador_ffn': 4, 'dropout': 0.3, 'tasa_aprendizaje': 0.0005, 'calentamiento': 500, 'suavizado_etiquetas': 0.1} |
   | Defecto: aptitud | (0.1173) |
   | Fragmento 1 (P2): evaluaciones / GPU / tiempo | |
   | Fragmento 2 (P3): evaluaciones / GPU / tiempo | |
   | Fragmento 3 (P4): evaluaciones / GPU / tiempo | |
   | Fusión: archivos / resultados / duplicados / incoherencias | 3 / 40 / 0 / ninguna |
   | 3 mejores aleatorios (aptitud y configuración) | |
   | Corte real de Colab (si se probó): evaluaciones guardadas antes / nuevas después | |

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
- **Issue 012 (P3):** modelos de griego en Colab. El notebook de `main` con un `COMMIT` igual o posterior a `5b741bf` (incluye la reanudación del entrenamiento). Necesita `resultados/en-la/real/cache_aptitud.json` en Drive para transferir la mejor de MMAS.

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
