# Guía para ejecutar el issue 011 (finalistas de latín)

Estado al 2026-12-01: el issue 010 está cerrado (`issues/done/010-noche-1-busquedas.md`). Esta guía la ejecuta **P1** en la RTX 4060. Todo el cómputo del 011 va en la 4060, no en Colab, para que los tres finalistas se entrenen y evalúen en el mismo hardware.

No hay que escribir código: solo copiar comandos, en orden, y anotar números en las tablas. Si algo sale distinto de lo que dice aquí, **para**, copia el error completo y mándalo al grupo. Nadie cambia código.

## Qué se hace y cuánto tarda

| Paso | Qué | Duración estimada |
|---|---|---|
| 1 | Reevaluar en la 4060 los 3 mejores aleatorios (criterio 1) | ≈ 8 min (3 × 2–3 min) |
| 2 | Entrenar a convergencia **mmas** | ≈ 40–60 min en el peor caso |
| 3 | Entrenar a convergencia **aleatoria** (la mejor tras el paso 1) | ≈ 40–60 min en el peor caso |
| 4 | Entrenar a convergencia **defecto** | ≈ 30–50 min en el peor caso |
| 5 | Evaluación **única** en prueba de los tres | ≈ 20–30 min |
| 6 | Subir a Drive y cerrar el issue | ≈ 15 min |

Cada época cuesta ≈ 1 min de entrenamiento + ≈ 1.5 min de validación completa (issue 009); el tope es 20 épocas y la paciencia es 3. En total, **de 2 a 3 h** si ninguno llega al tope. Los pasos 2–4 se pueden dejar corriendo en la noche.

**Reglas que no se rompen:**

- Un solo commit para todo el 011: `8b96ca9a595a6bdda16d3d5acda06da29dae3317`. Cada resultado guarda su commit en la huella y no debe cambiar entre un finalista y otro.
- El conjunto de prueba se usa **una sola vez**: el comando `evaluar` del paso 5 se corre cuando los tres finalistas ya terminaron. No lo uses como prueba de humo (si necesitas una, usa `--salida resultados_piloto`).
- Todo va a `resultados/` (sin `--salida`), nunca a `resultados_piloto/`.
- Mientras corre algo, la GPU es solo para eso: sin juegos, video, OBS ni `pytest`.

---

## Antes de empezar (2 minutos)

Laptop **conectada a la corriente**, modo de energía *Máximo rendimiento*, suspensión en *Nunca*, y cierra todo lo que use la GPU (igual que en `issues/instrucciones-p1-003.md`).

## Paso 0. Preparar

### 0.1 Fijar el commit

```powershell
git fetch
```

```powershell
git checkout --detach 8b96ca9a595a6bdda16d3d5acda06da29dae3317
```

```powershell
.venv\Scripts\Activate.ps1
```

Comprueba el commit y que no hay cambios sin confirmar:

```powershell
git rev-parse HEAD
```

```powershell
git status --porcelain --untracked-files=no
```

El primero debe imprimir `8b96ca9…`; el segundo no debe imprimir nada. (Si la guía misma, que vive en `main`, ya la tienes copiada, no pasa nada: quedarte en un commit fijo es lo esperado. Vuelves a `main` en el paso 6.)

### 0.2 Comprobar que están los resultados de la noche 1 y que no hay modelos viejos

```powershell
Get-ChildItem resultados\en-la\real
```

Deben estar `cache_aptitud.json` (MMAS) y `defecto_semilla0.json`. Ahora comprueba que **no** hay entrenamientos previos de latín, porque `entrenar_final.py` los reanudaría o los daría por terminados en lugar de entrenar:

```powershell
Get-ChildItem resultados\modelos -ErrorAction SilentlyContinue
```

Debe salir vacío o dar error de ruta inexistente. Si hay algo en `resultados\modelos\en-la`, muévelo fuera de `resultados\` antes de seguir.

### 0.3 Verificar el entorno

```powershell
python evaluar.py --verificar
```

Debe terminar con `Entorno listo.` y mostrar el mismo MD5 de la muestra de validación que en el issue 003 (`563153d1ec72ff0f5a89bbd4db5f56ca`).

---

## Paso 1. Reevaluar en la 4060 los 3 mejores aleatorios (criterio 1)

Se evalúa cada candidato con la misma aptitud de la búsqueda (presupuesto `real`, semilla 0). Cada uno tarda unos 2–3 minutos. Los resultados van a `resultados/evaluaciones/`, que no se mezcla con la búsqueda.

**Candidato 1** (T4: 0.195336): `d_model` 384, `heads` 8, cod. 4, dec. 5, FFN 4, `dropout` 0.1, LR 0.001, calent. 500, suav. 0.1

```powershell
python evaluar.py --presupuesto real --d_model 384 --heads 8 --capas_codificador 4 --capas_decodificador 5 --multiplicador_ffn 4 --dropout 0.1 --tasa_aprendizaje 0.001 --calentamiento 500 --suavizado_etiquetas 0.1 --salida resultados/evaluaciones/aleatoria_1_4060.json
```

**Candidato 2** (T4: 0.193986): `d_model` 384, `heads` 4, cod. 2, dec. 5, FFN 4, `dropout` 0.2, LR 0.0005, calent. 500, suav. 0.1

```powershell
python evaluar.py --presupuesto real --d_model 384 --heads 4 --capas_codificador 2 --capas_decodificador 5 --multiplicador_ffn 4 --dropout 0.2 --tasa_aprendizaje 0.0005 --calentamiento 500 --suavizado_etiquetas 0.1 --salida resultados/evaluaciones/aleatoria_2_4060.json
```

**Candidato 3** (T4: 0.184323): `d_model` 512, `heads` 4, cod. 4, dec. 2, FFN 2, `dropout` 0.2, LR 0.0005, calent. 500, suav. 0.1

```powershell
python evaluar.py --presupuesto real --d_model 512 --heads 4 --capas_codificador 4 --capas_decodificador 2 --multiplicador_ffn 2 --dropout 0.2 --tasa_aprendizaje 0.0005 --calentamiento 500 --suavizado_etiquetas 0.1 --salida resultados/evaluaciones/aleatoria_3_4060.json
```

Cada uno debe terminar con `Estado: ok`. Verifica en la línea `Configuración:` que sale la que corresponde (esos 9 valores) y anota `APTITUD`.

Para repetir la comparación con la mejor de MMAS no hace falta nada: ya se evaluó en la 4060 con el mismo código en la noche 1.

**Anota en esta tabla** (se copia al issue 011):

| Candidato | Aptitud en la T4 | Aptitud en la 4060 | Diferencia (4060 − T4) | Parámetros | Tiempo | Estado |
|---|---|---|---|---|---|---|
| 1 | 0.195336 | | | | | |
| 2 | 0.193986 | | | | | |
| 3 | 0.184323 | | | | | |

La diferencia esperada es pequeña (≈ 0.005 en el piloto). Si alguna es mayor de 0.02, anótalo y avisa al grupo, pero sigue.

**Elige la mejor aleatoria: la de mayor aptitud en la 4060.** Si hay empate dentro de 0.001, se queda la de mayor aptitud en la T4 (el candidato 1 antes que el 2 y que el 3). Anota cuál es y escríbela en el issue 011.

---

## Paso 2. Entrenar a convergencia: mmas

```powershell
python entrenar_final.py entrenar --par en-la --nombre mmas --desde resultados/en-la/real/cache_aptitud.json
```

Comprueba en las primeras líneas que `Configuración:` es la mejor de MMAS: `d_model` 512, `heads` 8, cod. 4, dec. 5, FFN 4, `dropout` 0.3, LR 0.0005, calent. 500, suav. 0.1 (aptitud en la búsqueda 0.195326). No debe imprimir el aviso de «aptitud FALSA».

Imprime una línea por época: pérdida, chrF de validación, `(mejor, guardado)` y `sin mejora k/3`. Termina con `Motivo de parada: paciencia` (o `tope_epocas`) y `Mejor modelo en: resultados\modelos\en-la\mmas`.

**Anota:** motivo de parada, épocas entrenadas, mejor época, chrF de validación de la mejor, tiempo total y memoria (si se imprime). El modelo tiene ≈ 37.7M parámetros: está por debajo del tope de 40M; si diera `rechazado_parametros` o falta de memoria, para y avisa.

## Paso 3. Entrenar a convergencia: aleatoria

Se pasan los 9 hiperparámetros **explícitos** (no `--desde`): así se entrena la mejor tras la reevaluación de la 4060, aunque no coincida con la que dice el JSON de la T4. Copia el comando del candidato que ganó en el paso 1.

**Si ganó el candidato 1:**

```powershell
python entrenar_final.py entrenar --par en-la --nombre aleatoria --d_model 384 --heads 8 --capas_codificador 4 --capas_decodificador 5 --multiplicador_ffn 4 --dropout 0.1 --tasa_aprendizaje 0.001 --calentamiento 500 --suavizado_etiquetas 0.1
```

**Si ganó el candidato 2:**

```powershell
python entrenar_final.py entrenar --par en-la --nombre aleatoria --d_model 384 --heads 4 --capas_codificador 2 --capas_decodificador 5 --multiplicador_ffn 4 --dropout 0.2 --tasa_aprendizaje 0.0005 --calentamiento 500 --suavizado_etiquetas 0.1
```

**Si ganó el candidato 3:**

```powershell
python entrenar_final.py entrenar --par en-la --nombre aleatoria --d_model 512 --heads 4 --capas_codificador 4 --capas_decodificador 2 --multiplicador_ffn 2 --dropout 0.2 --tasa_aprendizaje 0.0005 --calentamiento 500 --suavizado_etiquetas 0.1
```

Comprueba que la línea `Configuración:` es la del candidato elegido. **Anota** lo mismo que en el paso 2.

## Paso 4. Entrenar a convergencia: defecto

```powershell
python entrenar_final.py entrenar --par en-la --nombre defecto
```

Sin más argumentos usa la configuración por defecto del PRD (`d_model` 512, 8 cabezas, 3+3 capas, FFN 4, `dropout` 0.1, LR 0.0005, calent. 2000, suav. 0.1). **Anota** lo mismo que en el paso 2.

### Si el proceso se corta durante cualquiera de los tres entrenamientos

(Apagón, cierre de terminal, hibernación, el portátil se desconectó.) Repite **exactamente el mismo comando** (con los mismos argumentos): retoma desde la última época completa y lo dice con `Reanudando desde la época N/20`. Si ya había terminado, dice `Este entrenamiento ya había terminado: no se repite`. Si cambias algún argumento (paciencia, semilla, configuración…) se detiene con `EstadoIncompatible`: vuelve al comando original. `--desde-cero` rehace un finalista desde el principio; úsalo solo si de verdad hay que empezar de nuevo, y anótalo.

### Si se acorta la noche

Si los tres no caben, no se improvisa: avisa al grupo antes de recortar (`--max-epocas` o `--paciencia` distintos de los de los demás haría la comparación injusta; los tres deben usar los mismos valores).

---

## Paso 5. Evaluación única en prueba

**Antes de lanzarla, comprueba que los tres terminaron:**

```powershell
Get-ChildItem resultados\modelos\en-la
```

Deben estar las carpetas `aleatoria`, `defecto` y `mmas` (y **ninguna** `*.reanudacion`; esa carpeta se borra al terminar un entrenamiento).

```powershell
python entrenar_final.py evaluar --par en-la --ter
```

Traduce las 9 812 oraciones de prueba con haz 5 con cada modelo (≈ 3–8 min cada uno), calcula chrF, BLEU y TER con la firma de sacreBLEU y el bootstrap pareado de cada modelo frente a MMAS (1 000 remuestreos, unos minutos). El aviso `Parallel tests are not supported on Windows` es normal.

Debe terminar con tres líneas del estilo `mmas: chrF … | BLEU … | TER … | p frente a MMAS (chrF): —`, la `Firma chrF` y `Resultados en: resultados\prueba`. **Corre este comando una sola vez.**

**Anota** en esta tabla (se copia al issue 011):

| Configuración | chrF | BLEU | TER | p (chrF) frente a MMAS | Mejor época | chrF de validación |
|---|---|---|---|---|---|---|
| defecto | | | | | | |
| aleatoria | | | | | | |
| mmas | | — | | — | | |

Anota también la `Firma chrF` completa y el tiempo de cada decodificación.

Comprueba que se escribieron:

```powershell
Get-ChildItem resultados\prueba, resultados\prueba\hipotesis
```

Deben estar `resultados_prueba.json`, `ejemplos_en-la.json` y `hipotesis\en-la_{defecto,aleatoria,mmas}.txt`. Mira un par de traducciones de `ejemplos_en-la.json`: deben parecer latín y no estar vacías ni repetidas.

> **Si MMAS no gana** (probablemente empate técnico con la aleatoria, como en la búsqueda): es un resultado válido y se reporta tal cual. No se repite la evaluación ni se cambia nada para «arreglarlo».

---

## Paso 6. Subir a Drive y cerrar

### 6.1 Subir a Drive

Carpeta compartida de Drive, `resultados/`. **Cuidado:** P3 va a escribir ahí el resultado de griego en `resultados/prueba/resultados_prueba.json` (issue 012); **no sobrescribas ese archivo** con el tuyo. Haz lo siguiente:

1. Copia a Drive, sin tocar nada existente, estos archivos (no chocan con griego):
   - `resultados\prueba\ejemplos_en-la.json`
   - `resultados\prueba\hipotesis\en-la_defecto.txt`, `en-la_aleatoria.txt`, `en-la_mmas.txt` (a `resultados/prueba/hipotesis/`)
   - de cada `resultados\modelos\en-la\<nombre>\`: `metadatos.json` y `entrenamiento.json` (a `resultados/modelos/en-la/<nombre>/`). Los pesos (`model.safetensors`, ≈ 150 MB cada uno) también conviene subirlos, pero no son indispensables.
   - la carpeta `resultados\evaluaciones\` de las reevaluaciones del paso 1 (a `resultados/evaluaciones/`).
2. **Fusionar** `resultados_prueba.json` en el de Drive, sin pisar lo de griego. Con Drive para escritorio (cambia `RUTA_DRIVE` por la ruta de la carpeta compartida, por ejemplo `G:\Mi unidad\Sistema de traducción automática`):

   ```powershell
   python -c "import json; from traduccion import evaluacion; r=json.load(open('resultados/prueba/resultados_prueba.json',encoding='utf-8'))['resultados']; print(evaluacion.escribir_resultados_prueba(r'RUTA_DRIVE\resultados', r))"
   ```

   Esto reemplaza solo los registros de latín y conserva los de griego, si ya existen. Si no tienes Drive para escritorio, sube `resultados\prueba\resultados_prueba.json` con otro nombre (`resultados_prueba_latin.json`) y avisa a P2 para que lo fusione con el mismo comando.

### 6.2 Cerrar el issue en el repositorio

Vuelve a `main` y actualiza:

```powershell
git checkout main
```

```powershell
git pull
```

En `issues/011-finalistas-de-latin.md`, añade una sección `## Resultados (fecha)` con: el commit usado, la tabla del paso 1 (T4 frente a 4060) y la mejor aleatoria elegida, la tabla de entrenamiento (motivo de parada, épocas, mejor época y chrF de validación de cada finalista, tiempo), la tabla del paso 5 con la firma de sacreBLEU, y una nota con cualquier corte, reanudación o incidencia.

Marca los criterios:

- **Los 3 mejores aleatorios se reevalúan en la 4060 y se documenta la diferencia respecto a la T4**, si la tabla del paso 1 está completa.
- **Los tres finalistas se entrenan a convergencia con parada temprana sobre validación completa**, si los tres terminaron con `Motivo de parada`.
- **La evaluación en prueba produce chrF y BLEU de los tres, con firma de sacreBLEU**, si la tabla del paso 5 está completa.
- **El bootstrap pareado reporta MMAS frente a aleatoria y MMAS frente a por defecto**, si hay p en las dos filas.
- **Las 10 traducciones de ejemplo de los tres modelos están exportadas**, si existe `ejemplos_en-la.json` con los tres modelos.
- **Los resultados quedan en Drive con su huella**, si hiciste el paso 6.1.

Mueve el issue y súbelo:

```powershell
git mv issues/011-finalistas-de-latin.md issues/done/
```

```powershell
git add issues
```

```powershell
git commit -m "Issue 011: finalistas de latín"
```

```powershell
git push
```

No subas `resultados/` (está en `.gitignore`). Avisa al grupo con la tabla del paso 5.

## Después: qué sigue

- **Issue 014 (P4):** regenerar `notebooks/resultados.ipynb` apuntando `CARPETA_ENTRADA` a los resultados reales, y escribir resultados, análisis cualitativo y discusión con los números del paso 5. Los números del artículo deben coincidir con los exportados.
- **Issue 012 (P3):** el griego usa `resultados/en-la/real/cache_aptitud.json` de Drive para transferir la mejor de MMAS (ya está desde la noche 1).
- **Issue 015 (opcional):** modelo bidireccional de latín con la mejor configuración de MMAS, solo si sobra tiempo.

---

## Si algo falla

| Síntoma | Qué hacer |
|---|---|
| `Estado: sin_memoria` en una reevaluación (paso 1) | Cierra todo lo que use la GPU y repite. Es válido que quede con aptitud 0 y se anote. |
| El entrenamiento dice `Este entrenamiento ya había terminado: no se repite` al empezar | Había una carpeta vieja en `resultados\modelos\en-la\<nombre>`. Muévela fuera y repite (paso 0.2). |
| `EstadoIncompatible` al relanzar | El comando no es idéntico al original. Vuelve a escribirlo exactamente igual. |
| `rechazado_parametros` en un finalista | Para y avisa: la configuración excede los 40M de parámetros. |
| La GPU está a 0 % y la CPU al 100 % | PyTorch está usando la CPU. Revisa la sección 5.1 del README. |
| `evaluar` dice `no hay modelos entrenados` | La carpeta de salida no es `resultados`. No pasaste `--salida` en el entrenamiento, ¿verdad? Los modelos deben estar en `resultados\modelos\en-la\`. |
| `evaluar` falla con «otro tokenizador» | Algún modelo se entrenó con un `tok_la_8000.model` distinto del actual. Para y avisa. |
| Cualquier otro error en rojo | Copia **todo** el texto y mándalo al grupo. |
