# Three Categories of Korean Naming and Notation Patterns for Romanized Names: Data Construction and Comparison of Three Classification Methods

Yojun Moon, Mose Kim, Minsu Kim

POSTECH CSED490E Introduction to Natural Language Processing

## green

This paper addresses the problem of determining whether a name written in Roman letters follows Korean naming and notation patterns. Since notations where a Korean surname is combined with a Western-style name (David Kim) can be considered a Korean name or not depending on the purpose of use, the task was defined as a three-class classification by treating this as a separate class. A dataset of 4,788,667 entries was constructed, including approximately 370,000 real personal names, synthetic names, augmented Romanized Korean names, and rule-based labels, and a common test set of 30,000 entries was separated, ensuring that the training data and name/notation groups did not overlap. In this dataset, classifiers using LoRA applied to Qwen3-0.6B, a character n-gram language model-based generative classifier, and a linear SVM with character n-gram features plus notation distribution scores were trained and evaluated using the same procedure. The macro F1 scores on the common test set were 0.9959, 0.9896, and 0.9955, respectively. The difference in the number of errors between the pretrained language model and the linear SVM was 13 cases, and the character n-gram language model recorded a value 0.63%p lower with 16 seconds of training on a CPU. For all three methods, 77–82% of errors occurred in the class combining Western-style names with Korean surnames, and the specific names where errors were concentrated differed by method. Because 79% of the test set consists of synthetic names and labels were assigned according to the same rules as the training data, the reported figures cannot be interpreted as performance in real-world usage.

Keywords: Name classification, Romanization, character n-gram, LoRA, linear SVM

## 1. Introduction

PCSS (POSTECH Computer Scientist Search) is a service that finds and displays Korean researcher candidates among authors registered in DBLP. Currently, author names are sent to an external large language model API (Grok) to determine the likelihood of being a Korean name, and the results are reviewed by humans. Since an external request is made for each name, there are calling costs and dependency on external services, and it is also difficult to directly control the decision criteria. This study aims to replace this decision step with a local classifier that takes only the name string as input. Names missed in the candidate selection stage will not be subject to subsequent review, whereas incorrectly selected names will be excluded during the review process, so recall is prioritized over precision.

The subject of judgment is not an individual's nationality or ethnicity, but the pattern of the name string. Kim Minsoo and Min-soo Kim follow the conventions of Korean naming and Romanization, while Wei Zhang and Susan Gilbert do not. The gray area occurs in cases like David Kim, where a Korean surname is attached to a Western-style name. For users looking to identify Korean researchers abroad, this would be considered positive, while for users seeking only Korean name notations, it would be considered negative. Fixing this judgment in the label beforehand would result in a model usable for only one purpose. In this study, this type was separated into an independent class and the task was defined as non-Korean (class 0), Korean (class 1), and a combination of a Western-style name with a Korean surname (class 2). Binary judgment is made from the probabilities of the three classes according to the usage policy.

The labeled data required for this task is not publicly available. Sources that can provide actual Korean names in Roman letters along with nationality information are limited, and the fact that the same Korean name can be represented by multiple Roman spellings makes dataset construction and evaluation splits difficult. There are even fewer real names that fall into class 2. In this study, we focused on actual personal data and supplemented the scale with synthetic data and rule-based labels, and we established procedures to control leakage and label conflicts that may arise in the process.

The following question was set regarding classification methods: How much pre-trained language knowledge is needed to classify short strings consisting of two or three words? To investigate this, three methods with different underlying principles were compared. These are a discriminative model fine-tuned from a pre-trained language model, a generative model trained solely on character frequencies, and a linear discriminative model using designed features. The three methods share the same training data, the same common test set, and the same evaluation procedure.

The content of this paper is summarized in three points. First, it describes the procedure for constructing a three-class name dataset consisting of 4.79 million entries, as well as the label conflicts identified and the solutions implemented during the process. Second, it presents a common test set separated from the training data based on notation variation groups. Third, it compares the accuracy, training costs, and error types of the three methods using the same criteria.

## 2. Related Research

Research on inferring a person's country of origin or ethnic group from their name has shown that name strings contain statistically distinguishable information. Ye et al.[1] learned name embeddings from the distribution of names that appear together in email contact lists and used them for nationality classification. This method relies on large-scale contact data and, given that the classification categories are nationality groups, differs from the current task, which involves determining the notation pattern of a single name string.

Character n-grams have long been used as a means to capture the linguistic characteristics of short strings. Cavnar and Trenkle [2] classified the language and topic of documents based on the rank differences of character n-gram frequency profiles, and Konstantopoulos [3] trained a character n-gram-based language identification model for personal names, showing that names have distinctive features different from ordinary words. In the smoothing of n-gram language models, the methods of Kneser and Ney [4] and the comparative study by Chen and Goodman [5] are used as standard references. The character n-gram language model and SVM notation distribution scores in this study belong to this category. However, unlike previous studies that treated the entire name as a single string, this study divides names into word units and calculates the distribution fitness of each word separately. This is because Class 2 consists of names that contain words from different cultural backgrounds together in a single name.

LoRA[6] is widely used as a method to adapt pre-trained language models to small-scale tasks. Since it fixes the existing weights and trains only low-rank matrices, fine-tuning is possible with few training parameters. In this study, LoRA was applied to the 0.6B-scale base model of Qwen3[7]. Linear SVM has low training cost on high-dimensional sparse features and is easy to apply to large-scale data[8], and it has been used as a benchmark model for text classification combined with character n-gram features.

As far as the authors were able to confirm, no study has been found that takes Korean names written in Roman letters, treats the notation combining Western-style given names and Korean surnames as an independent class, and compares multiple types of methods on the same test set.

## 3. Data

### 3.1 Source

The data consists of five types of sources (Table 1). There are two types of real person data. The personal names collected from Wikidata are divided into Korean names and other names based on nationality information. In the official athlete lists of World Aquatics and World Rowing, non-Korean names were collected based on the nationality field recorded in the lists. For synthetic data, we used names from country-specific synthetic person data released by NVIDIA, as well as data obtained by converting synthetic Korean names into Roman letters. The last source is names directly generated in this study to supplement class 2.

Table 1. Data Source

| Source | Personality | Number of cases | Label basis |
|---|---|---:|---|
| Wikidata | Real person | 268,974 | Nationality |
| Official player roster | Real person | 105,597 | Nationality field of the list |
| NVIDIA synthetic characters by country | Synthesis | 2,406,132 | Country of the composite character |
| Romanization of synthetic Korean names | Synthesis | 1,859,438 | Original Korean Name |
| A combination of a Western first name and a Korean surname | Synthesis | 148,526 | Combination rules |
| Total | | 4,788,667 | |

The number of actual personal names is 374,571, which accounts for 7.8% of the total. Language models were not used for labeling.

### 3.2 Romanization Augmentation and Segmentation

Among the actual Korean names secured from Wikidata, 23,320 remained in Class 1. Considering that this scale makes it difficult to learn the diversity of Korean name notation, a synthetic Korean name was converted into multiple Romanized forms. The variations were made across three axes: the notation of the surname (Gang, Kang), the format of the given name (Gwanho, Gwan-ho, Gwan Ho), and the order of the surname and given name. For approximately 159,000 names, an average of about 12 notations were created per name.

If multiple spellings of the same name exist, one spelling could go into training while another goes into evaluation during random splitting. To prevent this, the spellings were grouped into connected groups and split by group. Spellings were connected into one group if the normalized strings were the same, if the strings were the same after removing spaces, hyphens, or punctuation, if the result was the same after sorting the word order, if the Wikidata identifier was the same, or if the original Korean name was the same. Groups containing both Korean and non-Korean labels, totaling 1,068 groups, were entirely excluded. Additionally, 23,978 groups connected to an existing real person binary benchmark (30,550 cases) were excluded from all splits. The split was approximately 8:1:1 by group, and the results are shown in Table 2.

Table 2. Number of cases by split (after separating the common test set)

| Division | Whole | Class 0 | Class 1 | Class 2 |
|---|---:|---:|---:|---:|
| train | 3,883,091 | 2,210,152 | 1,543,719 | 129,220 |
| validation | 484,344 | 276,787 | 191,939 | 15,618 |
| Internal test | 421,232 | 266,844 | 146,856 | 7,532 |

### 3.3 Three Classification Labels

Labels are determined by distinguishing between Korean and foreign sources and by using dictionaries. There are two dictionaries: a Korean surname dictionary and a Western-style given name dictionary. The Korean surname dictionary was created by counting the occurrences of each surname in the position of a surname in actual person data from both Korean and foreign sources, and only surnames with a Korean ratio (Korean count + 0.5) / (total count + 1) of 0.5 or higher were considered as class 2. Lee (0.79) is included, while Yang, Chang, Ma, Yi, Jin, etc., are excluded. Lim (0.51), Song (0.55), and Chung (0.57) are close to the threshold. The Western-style name dictionary consists of 7,677 entries selected from the frequency of given names in data from the US, UK, Canada, Australia, New Zealand, and Ireland.

If a Korean source does not have a Western-style name in the name part, it is classified as Class 1. If either a Korean or foreign source has a Western-style name in the name part and the surname is the target surname, it is classified as Class 2. All other foreign source names are Class 0. Cases where a Western-style name is attached to a non-target surname in a foreign source, like Jacob Chang, or cases where a Western-style name is mixed with a non-Korean name, like Eugene Seng Lee, are also classified as Class 0. The position of the surname follows the word order information of the source if available; if not, the last word is considered the surname. 3,029 cases where it was difficult to determine by rule, such as when it was uncertain whether the name was in Western style, were excluded from the training data.

Using this rule, only 3,844 instances of Class 2 were found from the existing sources. The shortfall was supplemented by combining Western first names with Korean surnames. We used 1,560 first names appearing at least 50 times in a Western name dictionary and 145 target surnames, extracting the names in proportion to the square root of their frequency and the surnames in proportion to the 0.75th power of actual Korean frequency to reduce the concentration on common spellings. There are five combination forms: first name and surname (Johnny Song, 49.0%), first name with Korean name and surname (Marc Sunbok Lee, 24.7%), first name with initial and surname (Calvin M. Jang, 14.0%), Korean name with first name and surname (Minsoo Daniel Kim, 8.2%), and first name with uppercase surname (David KIM, 4.1%). The 148,526 synthesized instances were split based on the Western first names so that the same Western first name appeared in only one of train, validation, or test.

The initial configuration included Class 2 (Lee Vicki), where the surname comes first. However, in foreign sources, entries like Kim Wilson, where the first word has the same spelling as a Korean surname and the last word is a given name, are, according to the rules, Class 0. The two types have the same form, 'Korean surname spelling + Western-style word,' so they cannot be distinguished by the string alone, and the same form had been assigned different labels. To resolve this conflict, Class 2 was limited to the notation where the given name comes first and the surname last, and 28,822 Class 2 entries with the surname first were removed. The removed names were not moved to Class 0 because they could be actual transcriptions of Koreans living abroad. Class 1 maintains both word orders.

Label quality was checked in two ways. We examined eight invariants across the entire dataset, including the correspondence between rule identifiers and labels and group overlaps in splits, and found no violations. When a language model, without seeing the labels, was asked to judge a sample of 3,224 cases extracted per rule and the results were compared, the weighted agreement rate by count was 99.7%. This sample inspection was conducted on data prior to word order corrections, and a comparison with human-assigned labels could not be made. The area where discrepancies were concentrated was Class 2 found from foreign sources. It was confirmed that names of Vietnamese, Cambodian, and Indian origin included in US data were entered into the Western-style name dictionary, resulting in Class 2 labels being assigned to names such as Cuc Lim, Socheata Lim, and Kalpeshkumar Baik. This error remains uncorrected.

### 3.4 Common Test Set

To compare the three methods under the same criteria, 30,000 cases were separated from the internal test split to serve as a common test set. There are 10,000 cases per class. Entire name groups were selected, and up to three notations per group were included in the test set, with the remaining 32,365 notations of the selected names removed from the data. For real person names and source-based class 2, which had fewer cases, only up to half of the available amount was used. The configuration is shown in Table 3.

Table 3. Composition of the Common Test Set

| Class | Category | Number of cases |
|---:|---|---:|
| 0 | Actual persons (Wikidata 3,466, athlete list 1,534) | 5,000 |
| 0 | Composite character | 5,000 |
| 1 | Real person (Wikidata) | 1,205 |
| 1 | Romanization of synthetic Korean names | 8,795 |
| 2 | Name found from existing sources | 224 |
| 2 | A combination of a Western first name and a Korean surname | 9,776 |

The number of real person names accounted for 6,216 cases (20.7%), which is higher than the proportion of the entire dataset. However, there are only 11 real persons in class 2. After splitting, it was confirmed that the same names and the same groups do not appear between the common test set and the train, validation, and internal test sets. The Western names used in synthetic class 2 do not appear in class 2 of the training data due to the split design, so this layer measures generalization to previously unseen Western names.

## 4. Method

### 4.1 Qwen3-0.6B and LoRA

Qwen3-0.6B-Base was used as a sequence classifier. Names were tokenized and input into the model, and a linear layer was placed on the hidden state of the last token to obtain logits for the three classes. The weights of the base model were fixed, and LoRA with rank 16 (alpha 32, dropout 0.05) was applied to the q, k, v, o projection matrices of the attention, training only the LoRA matrices and the classification layer. The loss was cross-entropy without class weights.

Training was conducted on 2 GPUs for 3 epochs. AdamW (learning rate 1e-4, weight decay 0.01) and a cosine learning rate schedule (warmup ratio 0.03) were used for optimization. The batch size was 64 per GPU, the maximum input length was 64 tokens, and the computation precision was bf16. Checkpoints were selected based on the validation macro F1 of each epoch. The validation macro F1 scores by epoch were 0.99474, 0.99576, and 0.99533, and the checkpoint from the second epoch was used as the final model. Training took 4 hours and 9 minutes.

### 4.2 Character n-gram Language Model

This method is a generative classifier that places a character language model for each class and determines which model better explains the name. As preprocessing, it performs NFKD decomposition, removes accents, converts to lowercase, joins parts connected by hyphens and apostrophes (Ji-hoon becomes jihoon), and removes characters that are not English letters.

The classification is carried out in three stages. In the first stage, a character 7-gram language model is trained for each class to calculate the log-likelihood log P(name | class) for the entire name. Smoothing uses interpolated Kneser-Ney and the discount is estimated from the data according to the order. Class 0 is a mixture of three sub-models for Chinese-speaking regions, Japan, and Others in the training data ratio (4.8%, 0.4%, 94.8%). In the second stage, the name is split into words, and log-likelihood ratios are calculated for each word using models trained on Korean name words and foreign name words. The maximum, minimum, mean, first word value, last word value of these log-likelihood ratios, as well as the number of Korean-style words and the total number of words, are used as features. In the third stage, the two likelihood ratios from the first stage and the seven features from the second stage are standardized and input into a multinomial logistic regression to obtain the probabilities for the three classes. The regression was trained using a validation split.

The reason for having the second stage lies in the structure of Class 2. When the full name is viewed as a single string, the score is determined by the product of character probabilities, so the Western-style part with more letters dominates the judgment. In the scores for each word, the two words of Isaac Jang appear as −20.1 and +6.3, clearly reflecting the composition of one foreign-style word and one Korean-style word.

The settings were chosen solely based on the validation split. The validation was divided into two groups by name, with regression trained on one side and evaluated on the other, then the roles were swapped and averaged. Values of n from 4 to 8 were compared, and since the macro F1 difference between 6 and 7 was within 0.0005, 7 was selected because it had a lower log loss. A mixed model that split class 0 into sub-models outperformed a single model for all n. Adding word-level features increased the class 2 F1 in validation from 0.9356 to 0.9670. Configurations that replaced the combination step with gradient boosting and subdivided the word model into four types were also tried, but the former lowered the validation macro F1, and the latter only improved by 0.0007, so they were not adopted. The final model has approximately 12.2 million n-grams.

### 4.3 Linear SVM and Standardized Distribution Scores

The baseline model applies LinearSVC to a 332,772-dimensional sparse vector composed of character n-gram TF-IDF and features of entity candidates and roles. The settings are C=1, class weight balanced, primal optimization, tol 1e-4.

After analyzing the errors of the baseline model, six additional scores were added. All scores are calculated from the per-character log probabilities of 1–4-gram backoff models trained on names of specific groups. There are three groups. The Korean-style distribution (K) made from the name components of class 1, the Chinese-speaking distribution (C) made from the class 0 names of Chinese-speaking countries (CN, HK, TW, MO), and the Western-style distribution (W) made from the first word of class 2 two-word names. Among the added scores, two are based on the contrast between Korean and Chinese distributions, calculating the difference in K and C log probabilities for the parts excluding the family name, assuming either the first word is the family name or the last word is the family name. The remaining four scores only have values when the last word is a candidate family name; for each name word, the value is calculated by subtracting the maximum of the other two distributions’ scores from one distribution’s score, and then aggregated as the maximum and mean over the words. External name dictionaries or whether the name is listed in a dictionary were not used as features.

These scores come from the statistics of groups divided according to labels, so creating a distribution from the entire training data and calculating scores for the same data causes leakage. The scores of the training rows were calculated using 3-fold cross-fitting. The original group, rows sharing the same Western name components, were linked, and folds were assigned to the linked groups. Each row was scored using a distribution made from the character frequencies of the two folds it did not belong to. For the validation and test data, the distribution learned from the entire training set was applied. The score scaling and smoothing settings, as well as SVM settings, were fixed before checking the results.

Four models were trained based on different combinations of additional scores, and the 'both types added' model with the highest validation macro F1 was selected. Fitting the SVM for the selected model took about 10 minutes, and the entire run including feature generation took 87 minutes.

## 5. Experimental Results

### 5.1 Evaluation Procedure

All three methods were trained on the train split and the best configuration was selected using the validation split, after which they were evaluated on a common test set with the configuration fixed. The main metric is the macro F1 of the three classes. Binary decisions were calculated using two policies. The inclusive policy treats classes 1 and 2 as positive and uses P(1)+P(2) as the score, while the exclusive policy treats only class 1 as positive and uses P(1) as the score. The threshold is 0.5. Since SVM outputs margins rather than probabilities, the binary metrics for SVM were calculated from the confusion matrix based on predicted classes.

### 5.2 Overall Results

Table 4 shows the results of the 3-class classification on the common test set. The macro F1 scores are 0.9959 for Qwen3 + LoRA, 0.9955 for linear SVM, and 0.9896 for the character n-gram language model. The first two methods have 122 and 135 incorrect cases, a difference of 13, which makes it difficult to determine superiority on a test set of 30,000 cases. By class, SVM performed best on class 0, while Qwen3 + LoRA performed best on classes 1 and 2.

Table 4. Results of the Common Test Set 3-Class Classification

| Method | macro F1 | Class 0 F1 | Class 1 F1 | Class 2 F1 | Wrong answer |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B + LoRA | 0.9959 | 0.9964 | 0.9965 | 0.9950 | 122 |
| Linear SVM + Notation Distribution Score | 0.9955 | 0.9979 | 0.9941 | 0.9945 | 135 |
| Character n-gram language model | 0.9896 | 0.9872 | 0.9959 | 0.9857 | 312 |

Table 5. Confusion Matrix (Rows: True Labels, Columns: Predictions)

| Correct answer | Qwen3 + LoRA (0 / 1 / 2) | Linear SVM (0 / 1 / 2) | Character n-gram LM (0 / 1 / 2) |
|---:|---|---|---|
| 0 | 9,986 / 12 / 2 | 9,984 / 11 / 5 | 9,965 / 17 / 18 |
| 1 | 10 / 9,988 / 2 | 14 / 9,985 / 1 | 12 / 9,979 / 9 |
| 2 | 49 / 47 / 9,904 | 12 / 92 / 9,896 | 212 / 44 / 9,744 |

All three methods have errors concentrated in class 2. Among all incorrect answers, the proportion where the correct answer is class 2 is 79% (96 cases) for Qwen3 + LoRA, 77% (104 cases) for SVM, and 82% (256 cases) for the character n-gram language model. The directions of the errors differ. The character n-gram language model mostly classified class 2 as non-Korean (212 cases), SVM classified them as Korean (92 cases), and Qwen3 + LoRA had similar numbers in both directions, 49 cases and 47 cases.

Table 6 shows the binary classification results. The names missed by the inclusion policy (FN) are 26 cases for SVM, 57 cases for Qwen3 + LoRA, and 219 cases for the character n-gram language model. In the exclusion policy, false positives occur when class 2 is classified as Korea, so the precision of SVM is the lowest at 0.9898.

Table 6. Binary Decision Results (Threshold 0.5)

| Method | Inclusive precision | Inclusive recall | Includes F1 | Exclusion precision | Exclusion recall | Exclude F1 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B + LoRA | 0.9993 | 0.9972 | 0.9982 | 0.9943 | 0.9988 | 0.9966 |
| Linear SVM + Notation Distribution Score | 0.9992 | 0.9987 | 0.9990 | 0.9898 | 0.9985 | 0.9941 |
| Character n-gram language model | 0.9982 | 0.9891 | 0.9936 | 0.9940 | 0.9979 | 0.9960 |

### 5.3 Effects of Components

In the character n-gram language model, using only the full name language model without word-level features yields a macro F1 of 0.9774 and a class 2 F1 of 0.9668 on the common test set. The final model, which includes word-level features, achieves 0.9896 and 0.9857 respectively, with the class 2 F1 increasing by 1.89 percentage points.

In SVM, the results were compared according to the type of additional scores (Table 7). The 273 errors of the baseline model decreased to 161 when adding Korean-style and Chinese-region comparative scores, to 146 when adding mixed component scores, and to 135 when adding both. The selected model correctly predicted 155 cases that the baseline model got wrong, but newly got 17 cases wrong that the baseline model had correctly predicted. Among the 138 reduced cases, 133 came from composite class 2 (from 228 to 95), while the errors in names from Chinese-region sources decreased from 14 to 10, and errors in real person names decreased from 26 to 21, showing a smaller reduction.

Table 7. Effect of Additional SVM Scores (Common Test Set)

| model | macro F1 | Class 2 F1 | Wrong answer |
|---|---:|---:|---:|
| Standard features | 0.9909 | 0.9876 | 273 |
| + Compared to Korean-style and Chinese-style | 0.9946 | 0.9931 | 161 |
| + Mixed ingredients | 0.9951 | 0.9940 | 146 |
| + Both (optional) | 0.9955 | 0.9945 | 135 |

### 5.4 Error Analysis

Errors in class 2 are concentrated on a few Western names. Qwen3 + LoRA got 79 cases wrong in composite class 2, of which 68 cases came from the four names Mirta (24 cases), Mirna (24 cases), Hope (13 cases), and Yessenia (7 cases). Among the Western names used in composite class 2 in the common test set, there were 12 names that Qwen3 + LoRA got wrong at least once. Names containing Mirta and Mirna were mostly judged as class 1, while names containing Hope and Yessenia were judged as class 0.

In the character n-gram language model, there were many errors for Ron (29 cases), Autumn (27 cases), Vladimir (24 cases), Penelope (12 cases), Esteban (11 cases), and Dillon (11 cases). Out of 256 class 2 errors, 230 were names consisting of two words, and the accuracy by type of compound combination was lowest for first and last name forms at 95.92%, while three-word forms were over 98.8%. Cases where class 2 was considered non-Korean include Vladimir Park, Pilar Chung, Jalen Lim, and cases considered Korean include Ron Son, Ron Jun.

The standard SVM model had many errors in Autumn (52 cases), Jeff (45 cases), Pilar (28 cases), Vladimir (23 cases), and Mirna (22 cases). In the selected model, the incorrect answers for Jeff and Mirna dropped to 0 cases, and Vladimir's dropped to 2 cases, but Autumn remained at 43 cases and Pilar at 21 cases, while Reina's incorrect answers increased from 6 cases to 13 cases.

There are names that overlap between methods and names that do not. Mirna had many errors in both the Qwen3 + LoRA and the SVM baseline models, while Vladimir and Autumn had many errors in the SVM baseline model and the character n-gram language model. On the other hand, Qwen3 + LoRA did not make a single mistake with names containing Autumn, Vladimir, or Ron.

Among the 224 cases of Class 2 found from existing sources, Qwen3 + LoRA got 17 wrong, the character n-gram language model got 18 wrong, and SVM got 9 wrong. All 17 cases for Qwen3 + LoRA were judged as Class 0. This includes types that were confirmed as labeling errors in Section 3.3, such as Cuc Lim, Socheata Lim, and Kalpeshkumar Baik, and the character n-gram language model also classified the same names as Class 0.

Errors in class 0 are few in number but biased toward real people. Of the 35 class 0 errors made by the character n-gram language model, 25 were actual personal names. Names like Thomas Ye and George Ho, which have a Chinese surname attached to a Western-style name, were classified as class 2, while names like Si Hui LEE were classified as class 1.

### 5.5 Results of real person names

The results of looking at only real personal names in the common test set are shown in Table 8. The accuracy for 1,205 actual Korean names is in the range of 0.992–0.995 for all three methods, which is lower than the accuracy for synthetic Korean names using the same model (Qwen3 + LoRA 0.9993, character n-gram language model 0.9986).

Table 8. Results of real person names in the common test set (–: not reported for the respective method)

| section | Number of cases | Qwen3 + LoRA | Linear SVM | Character n-gram LM |
|---|---:|---:|---:|---:|
| All wrong answers for actual people | 6,216 | 17 cases | 21 cases | – |
| Class 0 Real Person Accuracy | 5,000 | 0.9978 | – | 0.9950 |
| Class 1 real person accuracy | 1,205 | 0.9950 | 0.9917 | 0.9925 |
| Incorrect name of Chinese source | 756 | 8 cases | 10 cases | – |

In the existing binary benchmark consisting only of real people (30,550 cases, 2,819 positives), only the character n-gram language model was evaluated. When class 1 was considered positive, the precision was 0.9520, recall 0.9851, and F1 was 0.9683, and most of the 140 false positives were actual names from Chinese-speaking regions. The other two methods could not be evaluated on this benchmark.

### 5.6 Learning Cost

The training time was 16 seconds on CPU for the character n-gram language model, about 10 minutes on CPU for SVM fitting, and 4 hours 9 minutes on two GPUs for Qwen3 + LoRA. The character n-gram language model took about 0.3 seconds for 10,000 predictions. The inference speed of the other two methods and the memory usage of all three methods were not measured. The training time for SVM does not include the work spent designing features and comparing variant models.

## 6. Discussion

The difference in macro F1 between the pretrained language model and the linear SVM is 0.04%p, and the difference with the character n-gram language model is 0.63%p. Limited to this test set, the contribution of pretrained linguistic knowledge to accuracy is not large. The reason can be attributed to the nature of the task. Since the inputs are two or three words and the information needed for judgment is contained in the character sequences, it seems that most of that information can be obtained directly by estimating character n-gram statistics from millions of names. However, this interpretation has limitations. Since the test set and training data were created from the same source and follow the same rules, methods that fit the training distribution well are advantageous. It cannot be determined from this experiment whether the same ranking will hold for real names with a different distribution.

The change that increased accuracy the most in the two lightweight methods was breaking the name into words. With the character n-gram language model, the class 2 F1 score rose from 0.9668 to 0.9857 using word-level features, and for the SVM, it increased from 0.9876 to 0.9945 using component-level scores. Class 2 is defined by a structure in which Western-style words and Korean-style words coexist within a single name, and handling the entire name as one string or one n-gram set dilutes this structure in the aggregation process. Qwen3 + LoRA recorded the highest class 2 F1 without any specific design, possibly because the token-level contextual representation already contains information about word composition. We did not conduct an experiment to directly verify this point.

The phenomenon where errors in class 2 are concentrated on certain Western names is related to the design of the test set. Western names in the synthetic class 2 do not appear in class 2 of the training data, so the model has to infer that the name is Western from the character patterns observed in foreign names of class 0. Names like Mirna, Mirta, and Ron, which are similar to the Romanized representation of Korean syllables, tend to be treated as Korean names, while names like Vladimir, Pilar, and Esteban, which are from outside the English-speaking world, are likely to be treated as foreign names. That different methods concentrate errors on different names suggests that each method relies on different cues from the names. Since there are many cases where one method gets wrong names that another method gets correct, combining methods has the potential to reduce errors, although overlapping errors at the row level could not be aggregated.

Cases where class is determined solely by the last name are difficult to resolve using string information. Thomas Ye is class 0 and Vladimir Park is class 2, but the structure of the two names is the same, and the only difference is whether the last name is classified as a Korean surname. For surnames like Lim, Chung, or Song, where the Korean proportion is close to the threshold, the label itself changes depending on how the threshold is set. This type of error is closer to uncertainty arising from the task definition rather than a limitation of the model.

When interpreting the results of the SVM, two things should be considered. The additional scores were designed after analyzing the errors of the baseline model on the common test set. The selection of the variant model was made using only validation, and data leakage during the training process was blocked through cross-fitting; however, it cannot be said that the common test set was completely unobserved for this model. Also, the distribution for the Chinese-speaking region was created using the source country information, so it has more supervised information used in training than the other two methods that only used the name string and the three-class label.

The reasons why it is difficult to interpret the figures from this study as performance in real-world usage are as follows. 79% of the common test set consists of synthetic names, and the labels were assigned using the same rules and dictionary as the training data. Parts where the rules are incorrect are also treated as correct in the evaluation. Since the class ratio is 1:1:1, the precision differs from values in the DBLP environment, where non-Korean names are the majority. There are only 11 actual individuals in class 2, so there is no basis for judging performance on actual overseas Korean names. Overseas Korean names with the family name first were excluded from the data and not evaluated. The fact that accuracy is lower for actual individual names than for synthetic names, and that the F1 score of the character n-gram language model dropped to 0.9683 in the real individual benchmark, shows that figures from the synthetic-focused test set are optimistic.

## 7. Conclusion

We defined a task of classifying the Korean naming and notation patterns of Romanized names into three classes: non-Korean, Korean, and Western-style names combined with Korean surnames, and constructed a dataset of 4.79 million entries and a common test set of 30,000 entries. By grouping and splitting notation variations, we prevented different notations of the same name from being divided between training and evaluation. We also identified an issue where Class 2, with the surname first, had the same form as foreign names, causing label conflicts, and thus restricted the word order for Class 2.

The macro F1 on the common test set for the three methods was 0.9959 for Qwen3-0.6B + LoRA, 0.9955 for linear SVM, and 0.9896 for the character n-gram language model. The pre-trained language model and the linear model designed with features were not distinguishable on this test set, and the character n-gram language model reached a difference of 0.63 percentage points with 16 seconds of CPU training. The accuracy of lightweight methods was greatly influenced by the design that calculates distribution fitness by splitting names into word units. The remaining errors are categorized into three types: Western names seen for the first time, surnames shared across multiple cultures, and label errors.

There is still no evaluation data labeled by humans for actual DBLP names, and this is the biggest limitation of this study. In the future, we plan to re-evaluate the three methods using manually labeled samples that reflect the actual class distribution, and to compare all three methods on a real-person benchmark. There is also work remaining to organize names from other cultures mixed into Western name dictionaries and update a common test set, as well as to analyze overlaps in errors between methods and consider configurations for combining them.

## References

[1] J. Ye, S. Han, Y. Hu, B. Coskun, M. Liu, H. Qin, S. Skiena, "Nationality Classification Using Name Embeddings," Proceedings of the ACM Conference on Information and Knowledge Management (CIKM), 2017.

[2] W. B. Cavnar, J. M. Trenkle, "N-Gram-Based Text Categorization," Proceedings of the Symposium on Document Analysis and Information Retrieval (SDAIR), 1994.

[3] S. Konstantopoulos, "Learning Language Identification Models: A Comparative Analysis of the Distinctive Features of Names and Common Words," Proceedings of the International Conference on Language Resources and Evaluation (LREC), 2010. https://aclanthology.org/L10-1313/

[4] R. Kneser, H. Ney, "Improved Backing-off for M-gram Language Modeling," Proceedings of the IEEE International Conference on Acoustics, Speech, and Signal Processing (ICASSP), 1995.

[5] S. F. Chen, J. Goodman, "An Empirical Study of Smoothing Techniques for Language Modeling," Computer Speech & Language, vol. 13, no. 4, 1999.

[6] E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, W. Chen, "LoRA: Low-Rank Adaptation of Large Language Models," arXiv:2106.09685, 2021.

[7] A. Yang et al., "Qwen3 Technical Report," arXiv:2505.09388, 2025.

[8] R.-E. Fan, K.-W. Chang, C.-J. Hsieh, X.-R. Wang, C.-J. Lin, "LIBLINEAR: A Library for Large Linear Classification," Journal of Machine Learning Research, vol. 9, 2008.
