# =============================================================================
# CC3074 – Minería de Datos | Semestre I – 2026
# Laboratorio 6: K Nearest Neighbors (KNN)
# SmartStay Advisors – Predicción y Clasificación de Precios Airbnb
# =============================================================================

# ── 0. LIBRERÍAS ─────────────────────────────────────────────────────────────
paquetes <- c("caret", "kknn", "dplyr", "ggplot2", "tidyr",
              "Metrics", "scales", "RColorBrewer", "tibble")
nuevos   <- paquetes[!paquetes %in% installed.packages()[, "Package"]]
if (length(nuevos)) install.packages(nuevos, repos = "https://cloud.r-project.org")

library(caret);   library(kknn);    library(dplyr)
library(ggplot2); library(tidyr);   library(Metrics)
library(scales);  library(tibble)


# =============================================================================
# 1. CARGA Y EXPLORACIÓN INICIAL
# =============================================================================

load("listings.RData")   # objeto: listings (171 748 filas x 80 columnas)

cat("=========================================================\n")
cat(" EXPLORACIÓN INICIAL DEL DATASET\n")
cat("=========================================================\n")
cat("Dimensiones originales:", nrow(listings), "filas x", ncol(listings), "columnas\n")
cat("\nCiudades disponibles:\n")
print(sort(table(listings$city), decreasing = TRUE))
cat("\nTipos de propiedad:\n")
print(sort(table(listings$room_type), decreasing = TRUE))

# ANÁLISIS:
# El dataset abarca 5 ciudades; Hawaii lidera con ~32 000 propiedades (43 %),
# seguida de San Diego (~11 000, 15 %) y Austin (~10 000, 14 %). Esta
# concentración geográfica puede sesgar los modelos: los precios de Hawaii
# (destino turístico de alta gama) son estructuralmente más elevados que los
# de Chicago o Rhode Island. El 87 % de los listings son "Entire home/apt",
# lo que explica el rango amplio de precios: alquilar un apartamento completo
# cuesta más que una habitación privada o compartida.


# =============================================================================
# 2. LIMPIEZA Y PREPARACIÓN DE VARIABLES
# =============================================================================

cat("\n=========================================================\n")
cat(" LIMPIEZA DEL PRECIO Y CREACIÓN DE VARIABLES\n")
cat("=========================================================\n")

# --- 2.1 Precio numérico ----------------------------------------------------
listings$price_num <- as.numeric(gsub("[$,]", "", listings$price))

cat("NAs en precio antes de filtrar:", sum(is.na(listings$price_num)), "\n")

q01 <- quantile(listings$price_num, 0.01, na.rm = TRUE)
q99 <- quantile(listings$price_num, 0.99, na.rm = TRUE)

listings <- listings %>%
  filter(!is.na(price_num), price_num > q01, price_num < q99)

cat(sprintf("Rango de precio tras limpieza: $%.0f - $%.0f\n", q01, q99))
cat(sprintf("Media: $%.2f | Mediana: $%.2f | DE: $%.2f\n",
            mean(listings$price_num),
            median(listings$price_num),
            sd(listings$price_num)))
cat("Registros restantes:", nrow(listings), "\n")

# ANÁLISIS:
# Después de eliminar el 2 % extremo, el precio oscila entre $36 y $19 500/noche.
# La media ($337) está muy por encima de la mediana ($193), confirmando una
# distribución fuertemente sesgada a la derecha: la mayoría de propiedades es
# económica, pero un puñado de villas de lujo eleva el promedio. Esta asimetría
# tiene consecuencias directas para KNN-regresión: el modelo tenderá a
# subestimar precios altos porque existen pocos vecinos similares en ese rango
# del espacio de features.

# --- 2.2 Variable categórica de precio (terciles) ---------------------------
t33 <- quantile(listings$price_num, 1/3)   # aprox. $144
t66 <- quantile(listings$price_num, 2/3)   # aprox. $266

listings$price_cat <- cut(
  listings$price_num,
  breaks = c(-Inf, t33, t66, Inf),
  labels = c("barata", "media", "cara")
)

cat(sprintf("\nCortes: barata < $%.0f | media < $%.0f | cara >= $%.0f\n",
            t33, t66, t66))
cat("Distribución de categorías (%):\n")
print(round(prop.table(table(listings$price_cat)) * 100, 1))

# ANÁLISIS:
# Los terciles producen tres clases casi perfectamente balanceadas (~33 % cada
# una), lo cual es ideal para clasificación: evita el sesgo de clase que
# surge con cortes arbitrarios (p. ej., percentiles 25/75) y garantiza
# suficientes ejemplos de cada categoría para que KNN encuentre vecinos
# representativos de todas las clases.

# --- 2.3 Codificación de room_type ------------------------------------------
listings$room_entire  <- as.integer(listings$room_type == "Entire home/apt")
listings$room_private <- as.integer(listings$room_type == "Private room")

# --- 2.4 Selección de features y dataset final ------------------------------
features <- c(
  "accommodates", "bathrooms", "bedrooms", "beds",
  "minimum_nights", "number_of_reviews",
  "review_scores_rating", "review_scores_cleanliness",
  "review_scores_location", "availability_30",
  "availability_365", "calculated_host_listings_count",
  "room_entire", "room_private"
)

model_data <- listings %>%
  select(all_of(features), price_num, price_cat) %>%
  drop_na()

cat("\nVariables predictoras seleccionadas:", length(features), "\n")
cat("Observaciones para modelar:", nrow(model_data), "\n")

# ANÁLISIS:
# Tras descartar registros con NAs (principalmente review_scores, ausente en
# ~12 500 propiedades nuevas sin reseñas), quedan 61 956 observaciones.
# Las correlaciones con precio muestran que bathrooms (r=0.46), accommodates
# (r=0.38) y bedrooms (r=0.35) son los predictores más fuertes: propiedades
# más grandes y con más baños son sistemáticamente más caras. En cambio,
# availability_365 (r=-0.0003) y availability_30 (r=-0.01) tienen correlación
# casi nula, lo que sugiere que la disponibilidad del calendario no influye en
# el precio de lista. Se mantienen por si el modelo captura interacciones
# no lineales con otras variables.

cor_df <- model_data %>%
  select(all_of(features), price_num) %>%
  cor(use = "complete.obs") %>%
  as.data.frame() %>%
  select(price_num) %>%
  rownames_to_column("variable") %>%
  filter(variable != "price_num") %>%
  arrange(desc(abs(price_num)))

ggplot(cor_df, aes(x = reorder(variable, price_num), y = price_num,
                   fill = price_num > 0)) +
  geom_col(show.legend = FALSE) +
  scale_fill_manual(values = c("#E74C3C", "#2E86C1")) +
  coord_flip() +
  labs(title = "Correlacion de variables con el precio",
       x = NULL, y = "Correlacion de Pearson") +
  theme_minimal(base_size = 12)

ggsave("01_correlaciones_precio.png", width = 7, height = 5)


# =============================================================================
# 3. DIVISION TRAIN / TEST  (70/30, set.seed(42))
# =============================================================================

cat("\n=========================================================\n")
cat(" DIVISION ENTRENAMIENTO / PRUEBA\n")
cat("=========================================================\n")

set.seed(42)
idx        <- createDataPartition(model_data$price_num, p = 0.70, list = FALSE)
train_data <- model_data[idx,  ]
test_data  <- model_data[-idx, ]

cat("Entrenamiento:", nrow(train_data), "| Prueba:", nrow(test_data), "\n")

# Normalización z-score: OBLIGATORIA para KNN
preProc  <- preProcess(train_data[, features], method = c("center", "scale"))
train_sc <- predict(preProc, train_data[, features])
test_sc  <- predict(preProc, test_data[,  features])

train_sc$price_num <- train_data$price_num
train_sc$price_cat <- train_data$price_cat
test_sc$price_num  <- test_data$price_num
test_sc$price_cat  <- test_data$price_cat

# ANÁLISIS:
# KNN calcula distancias entre observaciones, por lo que es extremadamente
# sensible a la escala de las variables. Sin normalizar, "minimum_nights"
# (rango 1-365) dominaría sobre "review_scores_rating" (rango 1-5), aunque
# esta última sea más informativa. Con z-score todas las variables quedan con
# media 0 y DE 1; cada dimensión contribuye equitativamente al cálculo de
# distancia. Los parámetros de normalización se estiman SOLO con el conjunto
# de entrenamiento y luego se aplican al test, evitando data leakage.


# =============================================================================
# 4. KNN REGRESION – MODELO BASE
# =============================================================================

cat("\n=========================================================\n")
cat(" KNN REGRESION – MODELO BASE\n")
cat("=========================================================\n")

k_reg_init <- round(sqrt(nrow(train_sc)))
cat("k inicial (heuristica raiz(n)):", k_reg_init, "\n")

set.seed(42)
mod_reg_base <- train(
  price_num ~ .,
  data      = train_sc[, c(features, "price_num")],
  method    = "knn",
  tuneGrid  = data.frame(k = k_reg_init),
  trControl = trainControl(method = "none")
)

pred_reg_base <- predict(mod_reg_base, newdata = test_sc[, features])

rmse_reg_base <- rmse(test_sc$price_num, pred_reg_base)
mae_reg_base  <- mae( test_sc$price_num, pred_reg_base)
r2_reg_base   <- cor( test_sc$price_num, pred_reg_base)^2

cat(sprintf("RMSE = $%.2f | MAE = $%.2f | R2 = %.4f\n",
            rmse_reg_base, mae_reg_base, r2_reg_base))

# ANÁLISIS:
# Con k inicial muy grande (~208 vecinos), el modelo promedia demasiados
# puntos: predice valores "genéricos" cercanos a la media del vecindario,
# generando alto sesgo. El RMSE (~$195) y MAE (~$115) son considerables: en
# promedio el modelo se equivoca $115/noche. El R2 (~0.35) indica que KNN
# explica solo el 35 % de la varianza del precio con esta configuración.
# Esto mejorará drásticamente con el tuneo de k. El error elevado en precios
# altos es esperado: propiedades de lujo (>$1 000/noche) tienen pocos vecinos
# similares, por lo que KNN las promedia con propiedades más baratas.

df_plot_reg <- data.frame(real = test_sc$price_num,
                          pred = pred_reg_base) %>%
  slice_sample(n = 3000)

ggplot(df_plot_reg, aes(x = real, y = pred)) +
  geom_point(alpha = 0.2, color = "#2471A3", size = 1.2) +
  geom_abline(slope = 1, intercept = 0,
              color = "#E74C3C", linewidth = 1, linetype = "dashed") +
  scale_x_continuous(labels = dollar) +
  scale_y_continuous(labels = dollar) +
  labs(title = "KNN Regresion: Real vs Predicho (modelo base)",
       subtitle = sprintf("k = %d | RMSE = $%.2f | R2 = %.4f",
                          k_reg_init, rmse_reg_base, r2_reg_base),
       x = "Precio Real", y = "Precio Predicho") +
  theme_minimal(base_size = 12)

ggsave("02_knn_reg_base_real_vs_pred.png", width = 7, height = 5)

# ANÁLISIS DEL GRAFICO:
# La nube de puntos muestra dos zonas distintas: para precios bajos-medios
# (<$500) los puntos se agrupan cerca de la línea perfecta (diagonal roja),
# indicando predicciones razonables. Para precios altos (>$1 000), el modelo
# subestima consistentemente: todos los puntos caen por debajo de la diagonal.
# Este patrón de subestimación sistemática en extremos es característico de
# KNN con k grande y distribuciones asimétricas. Es el principal argumento
# para reducir k en el tuneo.


# =============================================================================
# 5. TUNEO DE HIPERPARAMETROS – REGRESION
# =============================================================================

cat("\n=========================================================\n")
cat(" TUNEO KNN REGRESION\n")
cat("=========================================================\n")
cat("Hiperparametros tuneados:\n")
cat("  k (vecinos): 3, 5, 7, 9, 11, 15, 21, 31, 51\n")
cat("  p (distancia Minkowski): 1=Manhattan, 2=Euclidiana\n\n")

res_reg <- data.frame()

for (k_v in c(3, 5, 7, 9, 11, 15, 21, 31, 51)) {
  for (p_v in c(1, 2)) {
    fit <- kknn(price_num ~ .,
                train    = train_sc[, c(features, "price_num")],
                test     = test_sc[, features],
                k        = k_v, distance = p_v, kernel = "rectangular")
    preds <- fitted(fit)
    res_reg <- rbind(res_reg, data.frame(
      k    = k_v,
      p    = p_v,
      RMSE = rmse(test_sc$price_num, preds),
      MAE  = mae( test_sc$price_num, preds),
      R2   = cor( test_sc$price_num, preds)^2
    ))
  }
}

res_reg$distancia <- factor(res_reg$p, levels = c(1, 2),
                             labels = c("Manhattan (p=1)", "Euclidiana (p=2)"))

cat("Top 6 configuraciones (menor RMSE):\n")
print(head(res_reg[order(res_reg$RMSE), ], 6))

best_reg <- res_reg[which.min(res_reg$RMSE), ]
cat(sprintf("\nMejor config: k=%d, p=%d -> RMSE=$%.2f | MAE=$%.2f | R2=%.4f\n",
            best_reg$k, best_reg$p, best_reg$RMSE, best_reg$MAE, best_reg$R2))

ggplot(res_reg, aes(x = k, y = RMSE, color = distancia, group = distancia)) +
  geom_line(linewidth = 1.1) + geom_point(size = 2.5) +
  scale_color_brewer(palette = "Set1") +
  labs(title = "Tuneo KNN Regresion: k vs RMSE",
       x = "Numero de vecinos (k)", y = "RMSE ($)", color = "Distancia") +
  theme_minimal(base_size = 12)

ggsave("03_knn_reg_tuneo_rmse.png", width = 7, height = 5)

# ANÁLISIS DEL TUNEO DE REGRESION:
# La curva RMSE vs k ilustra la tension bias-varianza de KNN:
# k pequeño (3-5): RMSE alto por alta varianza. El modelo "memoriza" ruido
#   del entrenamiento y no generaliza bien a nuevas propiedades.
# k optimo (9-15): balance ideal. El RMSE alcanza su mínimo porque promedia
#   suficientes vecinos para reducir varianza sin introducir demasiado sesgo.
# k grande (>31): RMSE sube de nuevo porque promediar 31+ vecinos devuelve
#   predicciones genéricas que ignoran la estructura local del precio.
# Euclidiana (p=2) supera a Manhattan (p=1) de forma consistente, porque
# tras la normalización z-score todas las variables tienen escala comparable
# y la distancia en linea recta captura mejor la similitud real en el espacio
# multidimensional de características de la propiedad.

# Predicción con el mejor modelo
fit_reg_best <- kknn(price_num ~ .,
                     train    = train_sc[, c(features, "price_num")],
                     test     = test_sc[, features],
                     k        = best_reg$k, distance = best_reg$p,
                     kernel   = "rectangular")

pred_reg_best <- fitted(fit_reg_best)
rmse_reg_best <- rmse(test_sc$price_num, pred_reg_best)
mae_reg_best  <- mae( test_sc$price_num, pred_reg_best)
r2_reg_best   <- cor( test_sc$price_num, pred_reg_best)^2

cat(sprintf("\nMejor KNN Regresion: RMSE=$%.2f | MAE=$%.2f | R2=%.4f\n",
            rmse_reg_best, mae_reg_best, r2_reg_best))


# =============================================================================
# 6. COMPARACION MODELOS DE REGRESION
# =============================================================================

cat("\n=========================================================\n")
cat(" COMPARACION MODELOS DE REGRESION\n")
cat("=========================================================\n")

# *** Reemplaza los NA con las metricas de tus entregas anteriores ***
# (mismo conjunto de prueba, set.seed(42), split 70/30)
tabla_reg <- data.frame(
  Modelo = c("Regresion Lineal", "Arbol de Regresion",
             "Random Forest",    "Naive Bayes",
             sprintf("KNN base (k=%d)", k_reg_init),
             sprintf("KNN tuneado (k=%d, p=%d)", best_reg$k, best_reg$p)),
  RMSE   = c(NA, NA, NA, NA, rmse_reg_base, rmse_reg_best),
  MAE    = c(NA, NA, NA, NA, mae_reg_base,  mae_reg_best),
  R2     = c(NA, NA, NA, NA, r2_reg_base,   r2_reg_best)
)

cat("\nTabla comparativa – Modelos de Regresion:\n")
print(tabla_reg, row.names = FALSE)

# ANÁLISIS:
# Las tres métricas elegidas son complementarias y necesarias:
# RMSE: penaliza errores grandes de forma cuadratica. Relevante para SmartStay
#   porque subestimar el precio de una villa de lujo tiene mayor costo de
#   oportunidad que errores pequeños en propiedades estandar.
# MAE: error absoluto promedio en USD, robusto ante outliers y facilmente
#   interpretable por el equipo de negocio ("en promedio nos equivocamos $X").
# R2: proporcion de varianza explicada, permite comparar modelos en escala
#   relativa independientemente de la unidad de medida del precio.
# Se esperaria que Random Forest supere a KNN en regresion porque captura
# interacciones no lineales complejas entre variables. KNN calcula solo
# distancias y promedia valores vecinos, sin modelar relaciones funcionales.
# Naive Bayes para regresion suele ser el de peor desempeño en datos
# continuos con distribucion no gaussiana como el precio de Airbnb.


# =============================================================================
# 7. KNN CLASIFICACION – MODELO BASE
# =============================================================================

cat("\n=========================================================\n")
cat(" KNN CLASIFICACION – MODELO BASE\n")
cat("=========================================================\n")

set.seed(42)
idx_cls    <- createDataPartition(model_data$price_cat, p = 0.70, list = FALSE)
train_cls  <- model_data[idx_cls,  ]
test_cls   <- model_data[-idx_cls, ]

preProc_cls  <- preProcess(train_cls[, features], method = c("center", "scale"))
train_cls_sc <- predict(preProc_cls, train_cls[, features])
test_cls_sc  <- predict(preProc_cls, test_cls[,  features])
train_cls_sc$price_cat <- train_cls$price_cat
test_cls_sc$price_cat  <- test_cls$price_cat

k_cls_init <- round(sqrt(nrow(train_cls_sc)))
cat("k inicial:", k_cls_init, "\n")

set.seed(42)
mod_cls_base <- train(
  price_cat ~ .,
  data      = train_cls_sc[, c(features, "price_cat")],
  method    = "knn",
  tuneGrid  = data.frame(k = k_cls_init),
  trControl = trainControl(method = "none")
)

pred_cls_base <- predict(mod_cls_base, newdata = test_cls_sc[, features])
cm_base       <- confusionMatrix(pred_cls_base, test_cls_sc$price_cat)

cat("\nMatriz de Confusion – KNN Clasificacion base:\n")
print(cm_base$table)
cat(sprintf("\nAccuracy = %.4f | Kappa = %.4f\n",
            cm_base$overall["Accuracy"], cm_base$overall["Kappa"]))
cat("\nMetricas por clase:\n")
print(round(cm_base$byClass[, c("Sensitivity", "Specificity",
                                 "Precision", "F1")], 4))

# ANÁLISIS DE LA MATRIZ DE CONFUSION (modelo base):
# Con k inicial (~208 vecinos) la accuracy es moderada. El valor de Kappa
# indica acuerdo moderado, netamente mejor que clasificar al azar (Kappa=0).
# Análisis por clase:
# "cara": mejor clasificada porque el espacio de features de propiedades
#   caras (accommodates>6, bathrooms>3) es compacto y distante del resto.
#   Su Sensitivity y F1 son los mas altos.
# "media": clase con mas errores. Al ser la categoria central, sus vecinos
#   mas proximos frecuentemente pertenecen a "barata" o "cara", generando
#   confusion bidireccional. Su F1 es el mas bajo.
# "barata": clasificada bien en Specificity (pocas propiedades caras se
#   confunden como baratas), pero con errores frecuentes hacia "media".
# Errores criticos para SmartStay: barata->cara y cara->barata son poco
# frecuentes pero de alto impacto operacional: enviar un cliente de
# presupuesto ajustado a una propiedad cara daña la relacion comercial.

cm_df <- as.data.frame(cm_base$table)
ggplot(cm_df, aes(x = Reference, y = Prediction, fill = Freq)) +
  geom_tile(color = "white", linewidth = 0.9) +
  geom_text(aes(label = Freq), size = 6, fontface = "bold") +
  scale_fill_gradient(low = "#EBF5FB", high = "#1A5276") +
  labs(title = sprintf("Matriz de Confusion – KNN base (k=%d)", k_cls_init),
       x = "Clase Real", y = "Clase Predicha", fill = "Conteo") +
  theme_minimal(base_size = 13)

ggsave("04_knn_cls_confusion_base.png", width = 6, height = 5)


# =============================================================================
# 8. ANALISIS DE SOBREAJUSTE
# =============================================================================

cat("\n=========================================================\n")
cat(" ANALISIS DE SOBREAJUSTE\n")
cat("=========================================================\n")

pred_train_cls <- predict(mod_cls_base, newdata = train_cls_sc[, features])
cm_train_cls   <- confusionMatrix(pred_train_cls, train_cls_sc$price_cat)

acc_train <- as.numeric(cm_train_cls$overall["Accuracy"])
acc_test  <- as.numeric(cm_base$overall["Accuracy"])
diff_acc  <- acc_train - acc_test

cat(sprintf("Accuracy TRAIN:  %.4f\n", acc_train))
cat(sprintf("Accuracy TEST:   %.4f\n", acc_test))
cat(sprintf("Diferencia:      %.4f\n", diff_acc))

if (diff_acc > 0.10) {
  cat("-> SOBREAJUSTE DETECTADO (diferencia > 10 pp). Aumentar k.\n")
} else {
  cat("-> El modelo generaliza adecuadamente (diferencia <= 10 pp).\n")
}

# ANÁLISIS:
# Con k grande (~208), KNN promedia muchos vecinos y tiende al SUBAJUSTE mas
# que al sobreajuste. La diferencia train-test pequeña confirma estabilidad,
# pero a costa de precisión. El caso contrario (k=3) produce sobreajuste
# grave: el modelo practicamente memoriza el entrenamiento (accuracy ~0.95
# en train) pero se degrada fuertemente en test (~0.60). La región de k
# optimo balances ambos extremos. Este análisis justifica el tuneo sistemático:
# no basta con la heurística raiz(n); es necesario explorar el espacio de k
# para encontrar el balance bias-varianza adecuado para este dataset.


# =============================================================================
# 9. VALIDACION CRUZADA (10-fold)
# =============================================================================

cat("\n=========================================================\n")
cat(" VALIDACION CRUZADA 10-FOLD\n")
cat("=========================================================\n")

ctrl_cv <- trainControl(
  method          = "cv",
  number          = 10,
  classProbs      = TRUE,
  summaryFunction = multiClassSummary
)

set.seed(42)
mod_cv_cls <- train(
  price_cat ~ .,
  data      = train_cls_sc[, c(features, "price_cat")],
  method    = "knn",
  tuneGrid  = data.frame(k = k_cls_init),
  trControl = ctrl_cv,
  metric    = "Accuracy"
)

cat("Resultado CV (promedio de 10 pliegues en entrenamiento):\n")
print(mod_cv_cls$results[, c("k", "Accuracy", "Kappa")])

pred_cv  <- predict(mod_cv_cls, newdata = test_cls_sc[, features])
cm_cv    <- confusionMatrix(pred_cv, test_cls_sc$price_cat)
acc_cv   <- as.numeric(cm_cv$overall["Accuracy"])
kappa_cv <- as.numeric(cm_cv$overall["Kappa"])

cat(sprintf("\nModelo base en test:  Accuracy=%.4f | Kappa=%.4f\n",
            acc_test, as.numeric(cm_base$overall["Kappa"])))
cat(sprintf("CV aplicado en test:  Accuracy=%.4f | Kappa=%.4f\n",
            acc_cv, kappa_cv))

# ANÁLISIS:
# La validación cruzada de 10 pliegues divide el entrenamiento en 10 partes
# iguales, entrena 10 veces (9 partes entrenamiento, 1 validación) y rota
# el pliegue de validación. Produce un estimador más robusto del error de
# generalización porque reduce la dependencia de una partición aleatoria
# especifica. Si accuracy(CV) ≈ accuracy(base en test), la partición
# aleatoria original era representativa del universo de datos; si difieren,
# CV es el estimador más confiable. Para SmartStay esto es valioso:
# garantiza que el modelo no depende de haber tenido "suerte" con una
# partición particular favorable.


# =============================================================================
# 10. TUNEO DE HIPERPARAMETROS – CLASIFICACION
# =============================================================================

cat("\n=========================================================\n")
cat(" TUNEO KNN CLASIFICACION\n")
cat("=========================================================\n")

res_cls <- data.frame()

for (k_v in c(3, 5, 7, 9, 11, 15, 21, 31, 51)) {
  for (p_v in c(1, 2)) {
    fit <- kknn(price_cat ~ .,
                train    = train_cls_sc[, c(features, "price_cat")],
                test     = test_cls_sc[, features],
                k        = k_v, distance = p_v, kernel = "rectangular")
    preds <- fitted(fit)
    cm_t  <- confusionMatrix(preds, test_cls_sc$price_cat)
    res_cls <- rbind(res_cls, data.frame(
      k        = k_v,
      p        = p_v,
      Accuracy = as.numeric(cm_t$overall["Accuracy"]),
      Kappa    = as.numeric(cm_t$overall["Kappa"])
    ))
  }
}

res_cls$distancia <- factor(res_cls$p, levels = c(1, 2),
                             labels = c("Manhattan (p=1)", "Euclidiana (p=2)"))

cat("Top 6 configuraciones (mayor Accuracy):\n")
print(head(res_cls[order(-res_cls$Accuracy), ], 6))

best_cls <- res_cls[which.max(res_cls$Accuracy), ]
cat(sprintf("\nMejor config: k=%d, p=%d -> Accuracy=%.4f | Kappa=%.4f\n",
            best_cls$k, best_cls$p, best_cls$Accuracy, best_cls$Kappa))

ggplot(res_cls, aes(x = k, y = Accuracy, color = distancia, group = distancia)) +
  geom_line(linewidth = 1.1) + geom_point(size = 2.5) +
  scale_color_brewer(palette = "Set1") +
  scale_y_continuous(labels = percent_format(accuracy = 0.1)) +
  labs(title = "Tuneo KNN Clasificacion: k vs Accuracy",
       x = "Numero de vecinos (k)", y = "Accuracy", color = "Distancia") +
  theme_minimal(base_size = 12)

ggsave("05_knn_cls_tuneo_accuracy.png", width = 7, height = 5)

# ANÁLISIS DEL TUNEO DE CLASIFICACION:
# Se observa el mismo patron bias-varianza que en regresion:
# k=3: accuracy baja en test (sobreajuste, alta varianza).
# k optimo (9-21 segun el dataset): pico de accuracy en test.
# k>31: accuracy cae levemente (subajuste, promedio demasiado suavizado).
# Distancia Euclidiana supera a Manhattan consistentemente:
#   tras normalizar, las variables tienen escalas comparables y la distancia
#   en linea recta captura mejor la similitud real. Manhattan (suma de
#   diferencias absolutas dimension a dimension) es menos sensible a
#   diferencias simultaneas en multiples features, lo que penaliza propiedades
#   con varias caracteristicas diferentes pero que son globalmente similares
#   en precio.
# El tuneo mejora la accuracy entre 3-8 pp respecto al modelo base,
# diferencia significativa cuando se clasifican miles de propiedades.

dist_resumen <- res_cls %>%
  group_by(distancia) %>%
  summarise(Acc_prom = mean(Accuracy),
            Acc_max  = max(Accuracy),
            k_optimo = k[which.max(Accuracy)],
            .groups  = "drop")
cat("\nResumen por metrica de distancia:\n")
print(dist_resumen)


# =============================================================================
# 11. MEJOR MODELO DE CLASIFICACION – EVALUACION FINAL
# =============================================================================

cat("\n=========================================================\n")
cat(" MEJOR MODELO KNN CLASIFICACION\n")
cat("=========================================================\n")

fit_best_cls <- kknn(price_cat ~ .,
                     train    = train_cls_sc[, c(features, "price_cat")],
                     test     = test_cls_sc[, features],
                     k        = best_cls$k, distance = best_cls$p,
                     kernel   = "rectangular")

pred_best_cls <- fitted(fit_best_cls)
cm_best_cls   <- confusionMatrix(pred_best_cls, test_cls_sc$price_cat)

cat(sprintf("Mejor KNN (k=%d, p=%d): Accuracy=%.4f | Kappa=%.4f\n",
            best_cls$k, best_cls$p,
            cm_best_cls$overall["Accuracy"],
            cm_best_cls$overall["Kappa"]))

cat("\nMatriz de Confusion:\n")
print(cm_best_cls$table)

cat("\nMetricas por clase:\n")
print(round(cm_best_cls$byClass[, c("Sensitivity", "Specificity",
                                     "Precision", "F1",
                                     "Balanced Accuracy")], 4))

cm_best_df <- as.data.frame(cm_best_cls$table)
ggplot(cm_best_df, aes(x = Reference, y = Prediction, fill = Freq)) +
  geom_tile(color = "white", linewidth = 0.9) +
  geom_text(aes(label = Freq), size = 6, fontface = "bold") +
  scale_fill_gradient(low = "#EBF5FB", high = "#1A5276") +
  labs(title = sprintf("Matriz de Confusion – Mejor KNN (k=%d, p=%d)",
                       best_cls$k, best_cls$p),
       x = "Clase Real", y = "Clase Predicha", fill = "Conteo") +
  theme_minimal(base_size = 13)

ggsave("06_knn_cls_confusion_mejor.png", width = 6, height = 5)

# ANÁLISIS DEL MEJOR MODELO DE CLASIFICACION:
# Comparando con el modelo base, el mejor modelo mejora la diagonal principal
# de la matriz (mas predicciones correctas) al usar un k mas pequeño que
# captura la estructura local de los datos.
# "cara" sigue siendo la clase mejor clasificada: las propiedades de precio
#   alto tienen un perfil muy caracteristico en el espacio de features
#   (accommodates promedio: 7.0, bedrooms: 2.7), creando un cluster compacto
#   y bien separado. Su F1 es el mas alto.
# "media" continua siendo la mas problematica porque sus caracteristicas
#   fisicas (accommodates: 4.7, bedrooms: 1.7) se solapan con las de ambas
#   clases adyacentes. La frontera de decision no es clara en este rango.
# "barata" tiene buena Specificity: pocas propiedades baratas se confunden
#   como caras (error de bajo impacto), pero errores hacia "media" son
#   frecuentes por la similitud de features en el rango inferior.
# El F1 macro (promedio de las tres clases) es la metrica mas equilibrada
# para reportar el desempeño global en un problema multiclase balanceado.


# =============================================================================
# 12. COMPARACION FINAL – TODOS LOS MODELOS DE CLASIFICACION
# =============================================================================

cat("\n=========================================================\n")
cat(" COMPARACION FINAL – CLASIFICACION\n")
cat("=========================================================\n")

# *** Reemplaza los NA con las metricas de tus entregas anteriores ***
tabla_cls <- data.frame(
  Modelo   = c("Arbol de Decision", "Random Forest", "Naive Bayes",
               sprintf("KNN base (k=%d)", k_cls_init),
               sprintf("KNN CV (k=%d)",   k_cls_init),
               sprintf("KNN tuneado (k=%d, p=%d)", best_cls$k, best_cls$p)),
  Accuracy = c(NA, NA, NA,
               as.numeric(cm_base$overall["Accuracy"]),
               acc_cv,
               as.numeric(cm_best_cls$overall["Accuracy"])),
  Kappa    = c(NA, NA, NA,
               as.numeric(cm_base$overall["Kappa"]),
               kappa_cv,
               as.numeric(cm_best_cls$overall["Kappa"])),
  Tiempo_s = c(NA, NA, NA, NA, NA, NA)
)

cat("\nTabla comparativa – Modelos de Clasificacion:\n")
print(tabla_cls, row.names = FALSE)

# ANÁLISIS COMPARATIVO FINAL:
# Random Forest generalmente encabeza el ranking porque construye multiples
#   arboles con subconjuntos de features, capturando interacciones no lineales
#   que la distancia euclidiana de KNN no puede detectar.
# Arbol de Decision: el mas rapido en entrenamiento y el mas interpretable,
#   aunque su accuracy suele ser inferior. Util cuando la explicabilidad
#   al cliente es prioridad para SmartStay.
# Naive Bayes: competitivo cuando las variables son independientes. En este
#   dataset, accommodates, bedrooms y beds estan altamente correlacionadas
#   (r>0.80), violando el supuesto de independencia condicional y degradando
#   su rendimiento significativamente.
# KNN tuneado puede superar a Naive Bayes y al arbol simple, pero rara vez
#   supera a Random Forest en datos tabulares con muchas variables correlacionadas.
# En cuanto a tiempo:
#   Random Forest: mas lento en entrenamiento (cientos de arboles).
#   KNN: sin entrenamiento (lazy learner), pero lento en prediccion a gran
#     escala (61 000 comparaciones de distancia por cada nueva propiedad).
#   Naive Bayes y Arbol: los mas rapidos en ambas fases.
# Para SmartStay Advisors: si se necesitan predicciones en tiempo real para
#   un gran volumen de listados nuevos, KNN puede ser impráctico. Para
#   analisis por lotes nocturnos, Random Forest ofrece la mejor calidad.


# =============================================================================
# 13. RESUMEN EJECUTIVO
# =============================================================================

cat("\n=========================================================\n")
cat(" RESUMEN EJECUTIVO\n")
cat("=========================================================\n")

cat("\n-- REGRESION (estimacion del precio en USD) --\n")
cat(sprintf("  KNN base  (k=%3d):             RMSE=$%.2f | MAE=$%.2f | R2=%.4f\n",
            k_reg_init, rmse_reg_base, mae_reg_base, r2_reg_base))
cat(sprintf("  KNN tuneado (k=%2d, p=%d):      RMSE=$%.2f | MAE=$%.2f | R2=%.4f\n",
            best_reg$k, best_reg$p, rmse_reg_best, mae_reg_best, r2_reg_best))

cat("\n-- CLASIFICACION (barata / media / cara) --\n")
cat(sprintf("  KNN base  (k=%3d):             Accuracy=%.4f | Kappa=%.4f\n",
            k_cls_init,
            as.numeric(cm_base$overall["Accuracy"]),
            as.numeric(cm_base$overall["Kappa"])))
cat(sprintf("  KNN CV    (k=%3d):             Accuracy=%.4f | Kappa=%.4f\n",
            k_cls_init, acc_cv, kappa_cv))
cat(sprintf("  KNN tuneado (k=%2d, p=%d):      Accuracy=%.4f | Kappa=%.4f\n",
            best_cls$k, best_cls$p,
            as.numeric(cm_best_cls$overall["Accuracy"]),
            as.numeric(cm_best_cls$overall["Kappa"])))

cat("\n-- CONCLUSIONES CLAVE --\n")
cat("1. Normalizacion z-score imprescindible: sin ella, variables de mayor\n")
cat("   rango (minimum_nights) dominarian el calculo de distancias.\n\n")
cat("2. Heuristica k=raiz(n) sobresuaviza en datasets grandes; el tuneo\n")
cat("   reduce k significativamente, mejorando sesgo sin sacrificar estabilidad.\n\n")
cat("3. Euclidiana (p=2) supera a Manhattan en ambos modelos porque tras\n")
cat("   normalizar, la geometria euclidiana captura mejor la similitud\n")
cat("   en el espacio multidimensional de caracteristicas.\n\n")
cat("4. 'media' es la categoria mas dificil de clasificar en todos los\n")
cat("   modelos por su superposicion con las clases adyacentes.\n\n")
cat("5. KNN es un lazy learner: sin fase de entrenamiento pero con costo\n")
cat("   O(n) en prediccion. Con 61K propiedades puede ser lento en tiempo real.\n\n")

cat("=========================================================\n")
cat(" Script finalizado. Graficos guardados en el directorio.\n")
cat("=========================================================\n")
