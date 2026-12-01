# Notebook ejecutor para Colab (o Azure, según la issue 002)

**Tipo:** HITL (requiere las cuentas de los integrantes)

## PRD de origen

`issues/prd.md`

## Qué construir

Permitir que los integrantes sin GPU aporten cómputo. Un notebook que monta la carpeta compartida de Drive, clona el repositorio en un commit fijo, instala las dependencias fijadas, verifica la huella de los artefactos y lanza un fragmento de búsqueda o un entrenamiento, guardando los resultados en Drive.

Si `issues/002-verificar-cuota-gpu-azure.md` concluye que Azure tiene GPU, la misma lógica se adapta a una VM de Azure (script en lugar de notebook).

Ver PRD: sección *Ejecución* y *Reproducibilidad*.

## Criterios de aceptación

- [x] El ejecutor pide solo: commit, método, fragmento (o modelo a entrenar) y carpeta de Drive.
- [x] Antes de entrenar, comprueba que el MD5 de los tokenizadores y el tamaño de los datos coinciden con los anotados en `issues/001-regenerar-artefactos-y-entorno.md`, y se detiene si no.
- [x] Cada uno de los 3 integrantes sin GPU ejecuta un fragmento mínimo con éxito y sus resultados aparecen en Drive. *P2 y P3 en el piloto; para P4 se acordó que cuenta su fragmento de la noche 1 (ver «Cierre»).*
- [x] La huella de esos resultados indica GPU T4 (o la de Azure) y el commit fijado.
- [x] Si la sesión se corta, al relanzar continúa desde la caché sin repetir evaluaciones. *Probado en modo local, con pruebas automáticas y, el 2026-12-01, con un corte real en Colab (ver «Prueba de corte real en Colab»).*

## Bloqueado por

- Bloqueado por `issues/001-regenerar-artefactos-y-entorno.md`
- Bloqueado por `issues/003-tracer-bullet-evaluacion-extremo-a-extremo.md`
- Bloqueado por `issues/005-busqueda-aleatoria-linea-base-y-fusion.md`

## Historias de usuario cubiertas

Por número, del PRD de origen:

- Historia de usuario 45
- Historia de usuario 48

## Estado (2026-11-30): hecho (cerrado por acuerdo, ver «Cierre»)

Hecho:

- `notebooks/ejecutor_colab.ipynb`: configuración en la primera celda; monta Drive, clona en el commit fijado y comprueba `HEAD` y árbol limpio, instala `requirements.txt` sin `torch`/`ipykernel`/`jupyter` (avisa si el PyTorch de Colab difiere del fijado), verifica la GPU, verifica la huella de los artefactos y se detiene si no coincide, lanza un fragmento con `buscar.py` escribiendo directamente en Drive y registra cada ejecución (commit, GPU, versión de PyTorch, huella de artefactos, comando, código de salida) en `ejecuciones/` de Drive.
- `traduccion/ejecutor.py` + `tests/test_ejecutor.py`: comprobación del commit, MD5 del tokenizador, MD5 y tamaño en bytes de la carpeta de datos, dependencias para Colab, aviso de versión de PyTorch, nombre de la GPU, comando de búsqueda y reanudación tras un corte (probada truncando la caché).
- Probado de extremo a extremo en **modo local** (Drive simulado en una carpeta temporal, artefactos simulados, `--aptitud falsa`, sin GPU); al relanzarlo continuó con 0 evaluaciones nuevas.
- Azure: descartado (cuota de GPU 0, ver `issues/done/002-verificar-cuota-gpu-azure.md`); no se hace versión para VM.
- ~~la noche 1 usa `3d189afa298b20062a8ead9003fe2121dd8154b9` (decidido en el cierre del 008).~~ Cambiado el 2026-12-01 a `8b96ca9` (ver «Cierre»); lo que sigue en este punto queda como historial. Cada cuenta abre el notebook de ese mismo commit (https://colab.research.google.com/github/Jeffreyrvs/Sistema-de-traducci-n-autom-tica/blob/3d189afa298b20062a8ead9003fe2121dd8154b9/notebooks/ejecutor_colab.ipynb) y escribe ese `COMMIT` en la primera celda: el notebook de `main` es más nuevo y no funciona con ese commit. Para entrenar finalistas (issues 011 y 012) se usa el notebook de `main` con un `COMMIT` igual o posterior a `6e098e3`. El repositorio es público, así que Colab no necesita token.

Falta:

- ~~Ruta real de la carpeta compartida de Drive y artefactos con la estructura `artefactos/tok_*.model` y `artefactos/datos/en_*`.~~ Hecho: el notebook localiza la carpeta por su ID (`ID_CARPETA_DRIVE`) y los artefactos están en Drive.
- ~~Anotar la huella de los artefactos en el issue 001 y copiarla en `HUELLA_ESPERADA`.~~ Hecho (calculada en Colab el 2026-11-25).
- ~~Comprobar en Colab que las versiones fijadas (probadas con Python 3.14) se instalan en su versión de Python.~~ Hecho: en Colab (Python 3.13.16) se instalan todas; PyTorch queda en el de Colab (2.14.1+cu130 frente al 2.15.0 fijado), con aviso y registrado en la huella.
- ~~Aptitud real (issue 003) desde Colab, con la GPU en la huella.~~ Hecho: con `PRESUPUESTO_TOKENS` y `PRESUPUESTO_EVALUACIONES` el notebook corre el piloto (resultados en `resultados_piloto/`, nunca en `resultados/`); la huella indica `Tesla T4` y el commit fijado. Detalle en `issues/008-corrida-piloto.md`, sección *Verificación en Colab*.
- ~~Fijar `COMMIT` en el commit que se use para la noche 1.~~ Hecho: `8b96ca9` (cambiado el 2026-12-01 desde `3d189af`, ver «Cierre»), que es también el valor por defecto del notebook de `main` y sirve para los issues 011 y 012.
- ~~Entrenamiento completo (issue 009): marcador `TODO issue 009` en la celda de lanzamiento.~~ Hecho por P2 (2026-11-30), ver abajo.
- P3 ejecutó los 3 fragmentos mínimos en su cuenta (9 evaluaciones `ok`, fusión coherente). **P2 hecho (2026-11-26):** fragmento 2 de 3 de la semilla 1 en su cuenta (Tesla T4, commit `3d189afa298b20062a8ead9003fe2121dd8154b9`, árbol limpio, `md5_tokenizador` `e5bc5e38…`, 78 463 pares, presupuesto 20 000 tokens), 3 evaluaciones guardadas en `resultados_piloto/` de Drive. Falta que **P4** ejecute al menos un fragmento mínimo en su cuenta (`APTITUD = "real"`, `PRESUPUESTO_TOKENS = "minimo"`, `PRESUPUESTO_EVALUACIONES = 9`, su `FRAGMENTO`) y comprobar la reanudación cortando una sesión real (*Desconectar y borrar entorno* a mitad de la celda 6).

## Entrenamiento y evaluación desde Colab (P2, 2026-11-30)

`TAREA` admite ahora `"entrenamiento"` y `"evaluacion"`, que lanzan `entrenar_final.py` (issue 009) para los issues 011 y 012:

- `TAREA = "entrenamiento"` entrena a convergencia `MODELO_A_ENTRENAR` (`"defecto"`, `"aleatoria"` o `"mmas"`). `"mmas"` y `"aleatoria"` toman su mejor configuración de la búsqueda de **latín** de la noche 1 en Drive (`resultados/en-la/real/cache_aptitud.json` y la aleatoria ya fusionada `aleatoria_semilla0.json`); en griego eso es la transferencia del issue 012. El modelo queda en `resultados/modelos/<par>/<modelo>/` de Drive. Si ya terminó, no se repite.
- `TAREA = "evaluacion"` evalúa en prueba todos los finalistas entrenados del par y escribe `resultados/prueba/` en Drive.
- En griego se entrena con la submuestra `artefactos/datos/en_el_300k/` y se verifica su huella con la clave `en-el-300k` de `HUELLA_ESPERADA` (valores del issue 007).
- Prueba de humo: `MAX_EPOCAS = 1` y `N_VALIDACION = 200`; con cualquiera de los dos fijado, todo va a `resultados_piloto/`.
- Si Colab corta un entrenamiento, al volver a ejecutar todo **se reanuda desde la última época completa** (estado guardado en `resultados/modelos/<par>/<modelo>.reanudacion/`, se borra al terminar). Añadido por P2 el 2026-11-30.

Lógica en `traduccion/ejecutor.py` (`comando_entrenamiento`, `comando_evaluacion`, `entrenamiento_terminado`, `clave_huella`, `RutasEjecutor.datos_entrenamiento`), probada en `tests/test_ejecutor_entrenamiento.py`, incluida una prueba de extremo a extremo que entrena y evalúa con los mismos comandos sobre una carpeta de Drive simulada. Falta una prueba de humo en Colab con la T4 (`TAREA = "entrenamiento"`, `MODELO_A_ENTRENAR = "defecto"`, `MAX_EPOCAS = 1`, `N_VALIDACION = 200`, y después `TAREA = "evaluacion"` requiere un `mmas`, que existirá tras la noche 1).

**Importante:** ~~el `COMMIT` de la noche 1 (`3d189af…`) no tiene este cambio.~~ Ya no aplica: la noche 1 usa `8b96ca9`, que sí lo tiene. Para entrenar desde Colab (issues 011 en Colab y 012) hay que usar un commit posterior a este.

## Cierre (2026-11-30)

Se cierra para no seguir bloqueando la noche 1 (issue 010), con dos criterios cubiertos por acuerdo del equipo:

- **Fragmento mínimo de P4:** P3 (3 fragmentos, 2026-11-25) y P2 (fragmento 2 de la semilla 1, 2026-11-26) lo cumplieron en sus cuentas. El código ya funcionó en dos cuentas distintas; lo único propio de cada cuenta es el acceso directo a la carpeta de Drive, sus permisos y que le asignen una T4. Para P4 cuenta su fragmento de la noche 1: si su cuenta falla, se nota en los primeros minutos y otro integrante corre ese fragmento.
- **Corte real en Colab:** la reanudación desde la caché está probada en modo local (0 evaluaciones nuevas al relanzar) y con pruebas automáticas (caché truncada). El intento en Colab del 2026-11-30 (semilla 3, fragmento 3 de 3, 300 000 tokens) no sirvió como prueba: el corte llegó cuando el fragmento ya había terminado (`nuevas en esta ejecución: 0`), porque la búsqueda aleatoria no imprime nada hasta el final y no se veía cuándo cortar. Riesgo aceptado: si una sesión se corta en la noche 1, se relanza con la misma configuración y se anota en el issue 010 cuántas evaluaciones nuevas hizo (debe ser el total del fragmento menos las ya guardadas).

**Para la noche 1:** ~~cada cuenta abre el notebook del commit `3d189af…` y escribe ese `COMMIT`~~. Cambiado el 2026-12-01: todos usan `8b96ca9a595a6bdda16d3d5acda06da29dae3317` (mismo código de búsqueda que `3d189af`) y el notebook de `main` tal cual, cambiando solo `FRAGMENTO`; P1 corre MMAS en la 4060 en ese mismo commit. **Para los issues 011 y 012** (entrenamiento desde Colab): notebook de `main` con un `COMMIT` igual o posterior a `5b741bf` (incluye la reanudación del entrenamiento).

## Prueba de corte real en Colab (P3, 2026-12-01)

Con `PRUEBA_CORTE = 1` (commit `879be0bb6943a59062e47f74c65cb2b412564b2c`, Tesla T4, PyTorch 2.14.1+cu130), búsqueda aleatoria, semilla 0, fragmento 1 de 1, aptitud falsa, 40 evaluaciones. El notebook cortó la sesión él mismo (`drive.flush_and_unmount()` + `runtime.unassign()`) a las 05:50:31 con **1** evaluación guardada en Drive. Al reconectar y *Ejecutar todas*, completó las 39 restantes sin repetir la guardada (total 40) y registró `PRUEBA DE CORTE SUPERADA` (código de salida 0, sin problemas) en `ejecuciones/20261201-055417_busqueda_aleatoria_en-la.json`. Esto cierra el riesgo aceptado del «Cierre»: Drive conserva lo escrito antes del corte y la caché reanuda igual que en modo local. Se usó la aptitud falsa; la reanudación desde la caché no depende del tipo de aptitud.
