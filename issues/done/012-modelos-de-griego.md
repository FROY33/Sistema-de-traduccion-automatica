# Modelos de griego: configuración por defecto y MMAS transferida

**Tipo:** HITL (titulares de las cuentas)

## PRD de origen

`issues/prd.md`

## Qué construir

Responder si una configuración ajustada en latín también ayuda en griego. En Colab (o Azure), sobre la submuestra fija de 300 000 pares, se entrenan a convergencia (tope ≈6 épocas) la configuración por defecto y la mejor de MMAS transferida sin cambios, y se evalúan una única vez en el conjunto de prueba de griego con el protocolo de `issues/done/009-entrenamiento-completo-y-evaluacion-final.md`.

Ver PRD: sección *Evaluación final* y *Plan de trabajo* (día 2).

## Criterios de aceptación

- [x] Ambos modelos se entrenan sobre exactamente la misma submuestra (MD5 verificado). *El notebook verificó la huella `en-el-300k` (`md5_datos` `390bef21…`) antes de cada entrenamiento.*
- [x] Si una sesión se corta, el entrenamiento se reanuda desde el último punto de control. *Probado el 2026-12-01 con un corte real en Colab (ver «Prueba de corte real del entrenamiento en Colab»).*
- [x] La evaluación en prueba produce chrF y BLEU de ambos, con firma de sacreBLEU, y bootstrap pareado entre ellos.
- [x] Las 10 traducciones de ejemplo de griego están exportadas. *`resultados/prueba/ejemplos_en-el.json` en Drive.*
- [x] Los resultados quedan en Drive con su huella. *`resultados/modelos/en-el/{defecto,mmas}/` y `resultados/prueba/` (commit `be5d002`, Tesla T4).*

## Bloqueado por

- Bloqueado por `issues/done/006-ejecutor-en-colab-o-azure.md` (hecho)
- Bloqueado por `issues/done/007-revision-y-submuestra-griego.md` (hecho: submuestra en `artefactos/datos/en_el_300k`, `md5_datos` `390bef2101ed0c04669b93af3ad42a82`)
- Bloqueado por `issues/done/009-entrenamiento-completo-y-evaluacion-final.md` (hecho)
- Bloqueado por `issues/done/010-noche-1-busquedas.md` (hecho)

## Historias de usuario cubiertas

Por número, del PRD de origen:

- Historia de usuario 55

## Reanudación del entrenamiento (P2, 2026-11-30)

El criterio *«Si una sesión se corta, el entrenamiento se reanuda desde el último punto de control»* ya está implementado en `traduccion/entrenamiento_completo.py`: tras cada época se guarda el estado completo (pesos actuales, optimizador, calendario, escalador de fp16, parada temprana, historial y generadores aleatorios) en `resultados/modelos/en-el/<modelo>.reanudacion/estado.pt`. Si Colab corta, volver a ejecutar todo el notebook con la misma configuración retoma desde la última época completa (solo se pierde la época en curso) y lo indica con `Reanudando desde la época N`. El estado solo se usa si es del mismo entrenamiento (configuración, semilla, datos, tokenizador…); si no, se detiene con un error claro. Se borra al terminar. `entrenar_final.py entrenar --desde-cero` rehace un finalista desde el principio.

Probado en `tests/test_reanudacion_entrenamiento.py`: un entrenamiento cortado a mitad y reanudado da **exactamente** el mismo historial y los mismos pesos que uno sin cortes. Falta comprobarlo en Colab (cortar con *Desconectar y borrar entorno* durante la segunda época y relanzar); se puede hacer en la primera sesión real de este issue.

Requiere un `COMMIT` que incluya este cambio (posterior a `56d4d09`) y el notebook de `main`.

## Prueba de corte automática

Para comprobar en Colab el segundo criterio sin cortar a mano (requiere un `COMMIT` posterior a este cambio; el `8b96ca9` de la noche 1 ya la tiene), en la celda de configuración del notebook ejecutor:

```python
TAREA = "entrenamiento"
PAR = "en-el"
MODELO_A_ENTRENAR = "defecto"
SEMILLA = 0
MAX_EPOCAS = 2
N_VALIDACION = 200
PRUEBA_CORTE = 1
```

Todo va a `resultados_piloto/` (si ya hay un `resultados_piloto/modelos/en-el/defecto/` terminado de otra prueba, hay que borrarlo antes). *Ejecutar todas*: al terminar la época 1 se ve `Prueba de corte: proceso cortado con la época 1 completa`, se sincroniza Drive y la sesión se desconecta sola (*Desconectar y borrar entorno de ejecución*). Volver a conectar (GPU T4) y *Ejecutar todas* sin cambiar nada: debe verse `Prueba de corte: hay un corte pendiente`, `Reanudando desde la época 1/2`, la línea de la época 2/2, `Reanudado 1 vez/veces tras un corte` y, al final, **`PRUEBA DE CORTE SUPERADA`**; la celda 7 muestra las épocas 1 y 2. Si sale `PRUEBA DE CORTE FALLIDA: <motivo>`, la celda se detiene con ese motivo. El veredicto queda en el registro de `ejecuciones/` y el marcador `ejecuciones/corte_pendiente_entrenamiento_en-el_defecto_semilla0_piloto.json` se borra.

## Prueba de corte real del entrenamiento en Colab (P3, 2026-12-01)

Con `PRUEBA_CORTE = 1` (notebook de `main`, Tesla T4), `TAREA = "entrenamiento"`, `PAR = "en-el"`, `MODELO_A_ENTRENAR = "defecto"`, semilla 0, `MAX_EPOCAS = 2`, `N_VALIDACION = 200`, en `resultados_piloto/`. El notebook cortó la sesión él mismo al terminar la época 1 (chrF de validación 39.84). Al reconectar y *Ejecutar todas* sin cambios: `Prueba de corte: hay un corte pendiente`, `Reanudando desde la época 1/2 (mejor chrF de validación hasta ahora: 39.84, en la época 1)`, época 2/2 con pérdida 3.071 y chrF de validación **54.42** (mejor, guardado), 274 s; `Reanudado 1 vez/veces tras un corte`, parada por `tope_epocas`, tiempo total 10.4 min y **`PRUEBA DE CORTE SUPERADA`**. Registro en `ejecuciones/20261201-062105_entrenamiento_defecto_en-el.json`. Esto también sirve como prueba de humo de `TAREA = "entrenamiento"` en la T4.

**Aviso de memoria:** al reanudar apareció `CUDACachingAllocator ... memory allocation failed with OOM ... trying to allocate 522190848 bytes (free: 343736320, total: 15637086208)`. Fue solo un aviso: el asignador liberó su caché, reintentó y la época terminó sin error. Pero indica que la configuración por defecto ya llena casi los 15 GB de la T4. Si la mejor de MMAS es más grande (más `d_model`, capas o `multiplicador_ffn`), puede dar una falta de memoria real en el entrenamiento de 6 épocas. Hay que revisar su tamaño antes de lanzarla y vigilar la primera época.

## Ajustes antes de correr (P2, 2026-12-01)

Tres cambios en el código del 009, encontrados al preparar este issue:

1. **Tope de parámetros en griego: 45 M.** La mejor de MMAS de latín (`d_model` 512, 4 + 5 capas, FFN ×4) tiene 37.7 M parámetros con el vocabulario de latín (8 000), pero **41.8 M** con el de griego (16 000), por encima del tope de 40 M de la búsqueda: se habría rechazado al arrancar. El tope existe para acotar la búsqueda en la 4060; para transferir la configuración *sin cambios* se usa `ejecutor.TOPE_PARAMETROS_GRIEGO = 45 M` solo en griego (`entrenar_final.py --tope-parametros`). Un modelo de 42 M cabe de sobra en la T4 (15 GB). La configuración por defecto tiene 30.3 M. *Para el artículo:* mencionar que la configuración transferida supera el tope de la búsqueda por el vocabulario griego.
2. **Prueba de griego: muestra fija de 10 000 pares.** La prueba filtrada tiene 138 912 pares (14 veces la de latín, 9 812); traducirla con haz 5 tardaría horas por modelo en la T4 y la evaluación no se puede reanudar si Colab corta. Se usa una muestra fija de 10 000 pares (semilla 0, la misma para ambos modelos; `TAMANO_PRUEBA` en `traduccion/entrenamiento_completo.py`, `--n-prueba 0` para la completa). Los registros anotan `tamano_prueba`, `tamano_prueba_completa` y `md5_indices_prueba`. *Para el artículo:* declararlo en la sección de evaluación.
3. **Memoria al reanudar.** El estado de reanudación se cargaba en la GPU y se quedaba ocupando ≈3 veces el modelo durante el resto del entrenamiento; es la causa probable del aviso `CUDACachingAllocator ... OOM` de la prueba de corte. Ahora se carga en CPU y se libera tras restaurarlo.

Probado en `tests/` (199 pruebas). Requiere un `COMMIT` que incluya este cambio.

## Cómo se ejecuta (P2, en lugar de P3)

Notebook de `main` en Colab (GPU T4), con el `COMMIT` del commit de estos ajustes. Tres ejecuciones, en este orden, cada una con *Ejecutar todas*; solo cambian `TAREA` y `MODELO_A_ENTRENAR`:

| Paso | `TAREA` | `MODELO_A_ENTRENAR` | Duración estimada |
|---|---|---|---|
| 1 | `"entrenamiento"` | `"defecto"` | ≈40–50 min (6 épocas como máximo) |
| 2 | `"entrenamiento"` | `"mmas"` | ≈1 h (modelo más grande) |
| 3 | `"evaluacion"` | (no se usa) | ≈20–30 min (2 modelos × 10 000 pares con haz 5) |

Resto de la configuración: `PAR = "en-el"`, `SEMILLA = 0`, `MAX_EPOCAS = None`, `N_VALIDACION = None`, `PRUEBA_CORTE = None`. El MMAS transferido toma su configuración de `resultados/en-la/real/cache_aptitud.json` (noche 1). Si Colab corta durante un entrenamiento, *Ejecutar todas* sin cambios lo reanuda desde la última época completa; si ya terminó, no se repite. La evaluación escribe `resultados/prueba/` en Drive.

## Resultados (P2, 2026-12-01)

Ejecutado por P2 en lugar de P3, en Colab (Tesla T4), notebook de `main` con `COMMIT = be5d002442583487aafffd3d32809db01df652d0`, semilla 0, submuestra `en_el_300k`.

**Entrenamiento** (validación: muestra fija de 5 000 pares; tope de 6 épocas):

| Modelo | Parámetros | Épocas | Mejor época | chrF validación | Parada | Tiempo | Reanudaciones |
|---|---|---|---|---|---|---|---|
| Defecto | 30.3 M | 6 | 6 | 57.37 | `tope_epocas` | 29.9 min | 0 |
| MMAS transferida | 41.8 M | 6 | 6 | 56.19 | `tope_epocas` | 40.3 min | 0 |

chrF de validación del MMAS por época: 43.26, 51.17, 53.60, 54.78, 55.63, 56.19 (≈6.5 min por época).

**Evaluación en prueba** (muestra fija de 10 000 de 138 912 pares, `md5_indices_prueba` `3a85a42bc0025c9335091a1e62dedbe7`, la misma para ambos; haz 5, penalización de longitud 1.0; bootstrap pareado con 1 000 remuestreos):

| Modelo | chrF | BLEU | p frente a MMAS (chrF) |
|---|---|---|---|
| **Defecto** | **58.25** | **34.54** | 0.001 |
| MMAS transferida | 57.00 | 32.79 | — |

Firmas de sacreBLEU: chrF `nrefs:1|case:mixed|eff:yes|nc:6|nw:0|space:no|version:2.6.0`; BLEU `nrefs:1|case:mixed|eff:no|tok:13a|smooth:exp|version:2.6.0`.

**Conclusión:** la configuración ajustada por MMAS en latín **no se transfiere** al griego: el defecto la supera por +1.25 de chrF y +1.75 de BLEU, con diferencia significativa (p = 0.001, el mínimo posible con 1 000 remuestreos).

**Para el artículo (issue 014):**

- Hipótesis, no comprobadas: (1) el MMAS lleva `dropout` 0.3 (el triple que el defecto); con 6 épocas sobre 300 000 pares, regularizar más puede frenar el aprendizaje (el MMAS seguía mejorando al cortarse); (2) la aptitud de la búsqueda se midió con 2 épocas sobre latín (78 463 pares), que favorece lo que funciona en un corpus pequeño y un entrenamiento corto; (3) son lenguas y corpus distintos (latín clásico frente al griego moderno de Europarl, ver issue 007).
- Limitaciones a declarar: ambos modelos pararon por el tope de 6 épocas con el chrF aún subiendo (no convergieron); la prueba es una muestra fija de 10 000 pares; la configuración transferida supera el tope de parámetros de la búsqueda (41.8 M frente a 40 M) por el vocabulario griego de 16 000 piezas.
