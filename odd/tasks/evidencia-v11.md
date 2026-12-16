# Evidencia adicional para la entrega v11
Rama local integracion/entrega-final, base 41a6a91. Entrega ask-on-risk: una actualización local, ~200 líneas propias además de fuentes del equipo y datos. Sin push ni fusión.
Pruebas: unittest con Python 3.12 en CPU, comprobación de ambos bancos y regeneración desde un ZIP nuevo.

## Specs
- S1. «EL REPO YA ESTA ACTUALIZADO?? con todo lo final , osea la rama que iba a estar organizada». Integrar los ensayos adicionales de Franco y la evaluación sin búsqueda sin cambiar las nueve evaluaciones oficiales.
- S2. «ok» a «¿Me autorizás a integrar los últimos avances desde GitHub mediante tu sesión de GitHub CLI y actualizar el ZIP, todavía sin hacer push?». Consulta de solo lectura de die-go12/pacman-rl por gh. Entrega local separada, sin publicar.
- S3. «excluye el md tambien , el que tengo pa estudiar , o no esta en esta carpeta por lo que no hay riesgo». No incluir apuntes personales, pesos, cachés o documentos internos.

## Tasks
- T1 · S1,S2 · verificada en 64d49cf (RED → GREEN), integración local directa de evidencia, adaptadores y comprobaciones; un solo paquete con verificación compartida.
- T2 · S1–S3 · verificada sobre la exportación de 64d49cf, verificación independiente de la compatibilidad de DQN y prueba del ZIP aislado.

## Log
- L1. EL REPO YA ESTA ACTUALIZADO?? con todo lo final , osea la rama que iba a estar organizada
- L2. 2026-12-16: «ok». GitHub main a34f615, entrega local 41a6a91. Se preserva Codigo_Canvas_integrado.zip. T1 y T2 continúan sobre el paquete entregado, sin reentrenamiento. Riesgo 3: opciones de recompensa compartidas con el control. Revisión nativa desactivada globalmente. Sincronización de memoria pendiente por sesión no registrada.
- L3. 2026-12-16: RED: el control rechazaba la escala 0,1 en comparison-pellets y faltaban los módulos de análisis y evaluación directa. GREEN: 7 pruebas específicas correctas. Fuentes de DQN fijadas a a34f615; los 62 archivos de datos concuerdan con sus blobs. Se conservaron las tres referencias oficiales de Gumbel sin duplicarlas. La búsqueda y la política directa se cotejan por modelo y clave de inicio.
- L4. T2: desde una copia extraída del candidato pasaron 22 pruebas en CPU (9 de comparación, 11 de DQN/Gumbel, 2 de integración). Los 47 archivos oficiales coinciden byte a byte con la entrega anterior, igual que las siete gráficas y metricas.json al regenerarlas. 57 enlaces locales y 100 módulos verificados. De ocho casos de opciones de entrenamiento DQN detenidos antes de inicializar la red, solo cambió la aceptación de 0,1 para comparison-pellets. Salida prevista: Codigo_Canvas_integrado_v11.zip. Reversión: retirar la actualización local completa, sin cambiar el ZIP anterior. Riesgo 3 por la configuración compartida; sin cambios de dependencias.
- L5. Verificación independiente completada. S1–S3 conformes en el candidato; ocho verificaciones de recompensa coinciden con la base, y un CSV alterado en un directorio temporal fue rechazado. El proceso principal confirmó de nuevo 300 pares y una diferencia de 6,74 niveles con Python 3.12. La revisión nativa sigue desactivada por configuración global.
- L6. T1 y T2 cerradas sobre 64d49cf. El ZIP de la unidad tiene 255 archivos, idénticos al candidato probado, sin pesos, vídeos, guía personal ni bitácoras. Presupuesto propio estimado: ~285 líneas de integración, pruebas y documentación; los datos de corrida y el código previo del equipo se contabilizan aparte. Para entregar se usa el archivo Codigo_Canvas_integrado_v11.zip. Sin push. Réplica de la bitácora en memoria pendiente por sesión no registrada.
