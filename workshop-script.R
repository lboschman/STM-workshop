#=========================================#
# Step 0: setting up and data preparation #
#=========================================#

# Load, and if necessary install, the required packages
necessary_packages <- c("stm", "readr", "servr", "tm", "tidyverse", "igraph")
lapply(necessary_packages, function(x) {
  if (!require(x, character.only = T)) {
    install.packages(x)
    require(x)
  }
})

# Set our working directory, which is the folder where we save our script
# Please adjust this to your own environemnt
setwd(MY_WORKING_DIRECTORY)

# The data folder containing the PDF files, relative to the folder above
data_dir = "data/Articles Circular economy furniture industry"


# Read in the corpus of texts to extract all text data from the pdf files
my_corpus <- VCorpus(DirSource(data_dir, pattern = ".pdf"),
                     readerControl = list(reader = readPDF))


# We have to process the data somewhat to get the metadata
# We define that in this function, which outputs a dataframe (table)
# with the columns text_data, year, month, year_bin
corpus2corpus <- function(vcorpus) {
  contents <- c()
  year <- c()
  month <- c()
  for (i in 1:length(vcorpus)) {
    contents <- append(contents, paste(vcorpus[[i]]$content, collapse = ' '))
    year <- append(year, as.numeric(format(
      vcorpus[[i]]$meta$datetimestamp, format = "%Y"
    )))
    month <- append(month, as.numeric(format(
      vcorpus[[i]]$meta$datetimestamp, format = "%m"
    )))
  }
  
  data.frame(
    text_data = contents,
    year = year,
    month = month,
    year_bin = as.integer(year > 2021)
  )
  
}

# Create the aforementioned dataframe
data <- corpus2corpus(my_corpus)

# Process the text data (stemming, lemmatization, etc.)
processed <- textProcessor(data$text_data, metadata = data)

# Plot the number of removed documents and words as a function of threshold
plotRemoved(processed$documents, lower.thresh = seq(1, 25, by = 1))

# Set the threshold and treat the data accordingly
model_data <- prepDocuments(processed$documents,
                            processed$vocab,
                            processed$meta,
                            lower.thresh = 5)


#===================================#
# Step 1: Train the first STM model #
#===================================#

# Search for what would be a good number of topics
sk <- searchK(
  documents = model_data$documents,
  vocab = model_data$vocab,
  K = seq(3, 20, by = 1),
  data = processed$meta,
)

# We plot the results for the search for K
# Held-out likelihood: how well does the model generalize to unseen data? (higher is better)
# Residuals: how much is still unexplained by the model? (lower is better)
# Semantic coherence: how well do topic words cluster together? (higher is better)
plot(sk)

# Reshape the data to something that can be easily plotted
kdf <- sk$results
for (colname in c("K", "semcoh", "exclus")){kdf[[colname]] <- unlist(kdf[[colname]])}

ggplot(kdf, mapping= aes(x = semcoh, y = exclus, label=K)) +
  geom_point() +
  geom_text(nudge_y = 0.05,
            size = 3,
            check_overlap = TRUE) +
  labs(title = "Semantic Coherence vs. Exclusivity", x = "Semantic Coherence", y = "Exclusivity") +
  theme_minimal()

# We set the number of topics to 11, but other arguments can be made
# It remains a human choice however
n_topics <- 5


# We train a first model with these topics
first_model <- stm(
  model_data$documents,
  vocab = model_data$vocab,
  K = n_topics,
  max.em.its = 75,
  data = model_data$meta,
  init.type = "Spectral"
)

# Have a first look at the topics
plot(first_model, type = "summary")

# Make a dataframe for semantic coherence and exclusivity of the topics
coh <- semanticCoherence(first_model, model_data$documents)
exc <- exclusivity(first_model)
df <- data.frame(
  Topic = 1:length(coh),
  Coherence = coh,
  Exclusivity = exc
)

# Plot this dataframe to inspect the topics
ggplot(df, aes(x = Coherence, y = Exclusivity, label = Topic)) +
  geom_point() +
  geom_text(nudge_y = 0.05,
            size = 3,
            check_overlap = TRUE) +
  labs(title = "Semantic Coherence vs. Exclusivity", x = "Semantic Coherence", y = "Exclusivity") +
  theme_minimal()

# Have a more in-depth look at the topics
labelTopics(first_model, n = 5)
# For an even more detailed look
toLDAvis(first_model, model_data$documents)


#=========================================================#
# Step 2: Use a simple covariate for the topic prevalence #
#=========================================================#

sk_simple_covariate <- searchK(
  documents = model_data$documents,
  vocab = model_data$vocab,
  K = seq(3, 20, by = 1),
  prevalence = ~ year_bin,
  data = processed$meta,
  # gamma.prior = 'L1'
)

simple_kdf <- sk_simple_covariate$results
for (colname in c("K", "semcoh", "exclus")){simple_kdf[[colname]] <- unlist(simple_kdf[[colname]])}

ggplot(simple_kdf, mapping= aes(x = semcoh, y = exclus, label=K)) +
  geom_point() +
  geom_text(nudge_y = 0.05,
            size = 3,
            check_overlap = TRUE) +
  labs(title = "Semantic Coherence vs. Exclusivity", x = "Semantic Coherence", y = "Exclusivity") +
  theme_minimal()

plot(sk_simple_covariate)
n_topics_simple_covariate <- 9

simple_covariate_model <- stm(
  model_data$documents,
  vocab = model_data$vocab,
  K = n_topics_simple_covariate,
  prevalence = ~ year_bin,
  max.em.its = 75,
  data = model_data$meta,
  init.type = "Spectral"
)

# Study the model and its output
plot(simple_covariate_model, type = "summary")

coh <- semanticCoherence(simple_covariate_model, model_data$documents)
exc <- exclusivity(simple_covariate_model)

df <- data.frame(
  Topic = 1:length(coh),
  Coherence = coh,
  Exclusivity = exc
)

ggplot(df, aes(x = Coherence, y = Exclusivity, label = Topic)) +
  geom_point() +
  geom_text(nudge_y = 0.05,
            size = 3,
            check_overlap = TRUE) +
  labs(title = "Semantic Coherence vs. Exclusivity", x = "Semantic Coherence", y = "Exclusivity") +
  theme_minimal()

plot(simple_covariate_model, type = "summary")
labelTopics(simple_covariate_model, n = 5)
toLDAvis(simple_covariate_model, model_data$documents)

# Estimate the effect of the covariate
effect_model <- estimateEffect(1:n_topics_simple_covariate ~ year_bin,
                               simple_covariate_model,
                               metadata = data)

#=======================================================#
# Step 3: use a cubic spline interpolation as covariate #
#=======================================================#

sk_spline_covariate <- searchK(
  documents = model_data$documents,
  vocab = model_data$vocab,
  K = seq(3, 20, by = 1),
  prevalence = ~ s(year, df = 3),
  data = processed$meta,
  gamma.prior = 'L1'
)

plot(sk_spline_covariate)

spline_kdf <- sk_spline_covariate$results
for (colname in c("K", "semcoh", "exclus")){spline_kdf[[colname]] <- unlist(spline_kdf[[colname]])}

ggplot(spline_kdf, mapping= aes(x = semcoh, y = exclus, label=K)) +
  geom_point() +
  geom_text(nudge_y = 0.05,
            size = 3,
            check_overlap = TRUE) +
  labs(title = "Semantic Coherence vs. Exclusivity", x = "Semantic Coherence", y = "Exclusivity") +
  theme_minimal()


n_topics_spline_covariate <- 9

spline_covariate_model <- stm(
  model_data$documents,
  vocab = model_data$vocab,
  K = n_topics_spline_covariate,
  prevalence =  ~ s(year, knots=2),
  max.em.its = 75,
  data = model_data$meta,
  init.type = "Spectral"
)

# Study the spline covariate model and its output
plot(spline_covariate_model, type = "summary")

spline_coh <- semanticCoherence(spline_covariate_model, model_data$documents)
spline_exc <- exclusivity(spline_covariate_model)

df <- data.frame(
  Topic = 1:length(spline_coh),
  Coherence = spline_coh,
  Exclusivity = spline_exc
)

ggplot(df, aes(x = Coherence, y = Exclusivity, label = Topic)) +
  geom_point() +
  geom_text(nudge_y = 0.05,
            size = 3,
            check_overlap = TRUE) +
  labs(title = "Semantic Coherence vs. Exclusivity", x = "Semantic Coherence", y = "Exclusivity") +
  theme_minimal()

plot(spline_covariate_model, type = "summary")
labelTopics(spline_covariate_model, n = 5)
toLDAvis(spline_covariate_model, model_data$documents)

# Estimate the effect of the covariate on topic number 8
effect_model <- estimateEffect(c(8) ~ s(year, knots=2), spline_covariate_model, metadata = data)
plot(effect_model, "year", model = spline_covariate_model, method = "continuous")
