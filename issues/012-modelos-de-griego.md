# Modelos de griego: configuración por defecto y MMAS transferida

**Tipo:** HITL (titulares de las cuentas)

## PRD de origen

`issues/prd.md`

## Qué construir

Responder si una configuración ajustada en latín también ayuda en griego. En Colab (o Azure), sobre la submuestra fija de 300 000 pares, se entrenan a convergencia (tope ≈6 épocas) la configuración por defecto y la mejor de MMAS transferida sin cambios, y se evalúan una única vez en el conjunto de prueba de griego con el protocolo de `issues/done/009-entrenamiento-completo-y-evaluacion-final.md`.

Ver PRD: sección *Evaluación final* y *Plan de trabajo* (día 2).

## Criterios de aceptación

- [ ] Ambos modelos se entrenan sobre exactamente la misma submuestra (MD5 verificado).
- [ ] Si una sesión se corta, el entrenamiento se reanuda desde el último punto de control.
- [ ] La evaluación en prueba produce chrF y BLEU de ambos, con firma de sacreBLEU, y bootstrap pareado entre ellos.
- [ ] Las 10 traducciones de ejemplo de griego están exportadas.
- [ ] Los resultados quedan en Drive con su huella.

## Bloqueado por

- Bloqueado por `issues/done/006-ejecutor-en-colab-o-azure.md` (hecho)
- Bloqueado por `issues/done/007-revision-y-submuestra-griego.md` (hecho: submuestra en `artefactos/datos/en_el_300k`, `md5_datos` `390bef2101ed0c04669b93af3ad42a82`)
- Bloqueado por `issues/done/009-entrenamiento-completo-y-evaluacion-final.md` (hecho)
- Bloqueado por `issues/010-noche-1-busquedas.md`

## Historias de usuario cubiertas

Por número, del PRD de origen:

- Historia de usuario 55

## Reanudación del entrenamiento (P2, 2026-11-30)

El criterio *«Si una sesión se corta, el entrenamiento se reanuda desde el último punto de control»* ya está implementado en `traduccion/entrenamiento_completo.py`: tras cada época se guarda el estado completo (pesos actuales, optimizador, calendario, escalador de fp16, parada temprana, historial y generadores aleatorios) en `resultados/modelos/en-el/<modelo>.reanudacion/estado.pt`. Si Colab corta, volver a ejecutar todo el notebook con la misma configuración retoma desde la última época completa (solo se pierde la época en curso) y lo indica con `Reanudando desde la época N`. El estado solo se usa si es del mismo entrenamiento (configuración, semilla, datos, tokenizador…); si no, se detiene con un error claro. Se borra al terminar. `entrenar_final.py entrenar --desde-cero` rehace un finalista desde el principio.

Probado en `tests/test_reanudacion_entrenamiento.py`: un entrenamiento cortado a mitad y reanudado da **exactamente** el mismo historial y los mismos pesos que uno sin cortes. Falta comprobarlo en Colab (cortar con *Desconectar y borrar entorno* durante la segunda época y relanzar); se puede hacer en la primera sesión real de este issue.

Requiere un `COMMIT` que incluya este cambio (posterior a `56d4d09`) y el notebook de `main`.
