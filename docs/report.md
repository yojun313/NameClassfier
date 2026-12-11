# Three-Class Classification of Korean Naming and Romanization Patterns in Romanized Names: Data Construction and Comparison of Three Classification Methods

Yojun Moon, Mose Kim, Minsu Kim

POSTECH CSED490E Introduction to Natural Language Processing

## Abstract

This paper addresses the problem of determining whether a name written in Roman letters follows Korean naming and romanization patterns. Since romanizations where a Korean surname is combined with a Western given name (David Kim) can be considered a Korean name or not depending on the purpose of use, the task was defined as a three-class classification by treating this as a separate class. A dataset of 5,280,748 entries was constructed, by adding synthetic names, romanization augmentation of Korean names, and rule-based labels to approximately 370,000 names of real people, and a shared test set of 30,000 entries was separated, whose names and name groups do not overlap with the training data. On this dataset, a classifier applying LoRA to Qwen3-0.6B, a generative classifier based on a character n-gram language model, and a linear SVM with character n-gram features plus style-profile scores were trained and evaluated using the same procedure. The macro F1 scores on the shared test set were 0.9944, 0.9892, and 0.9927, respectively. The pretrained language model made the fewest errors (169), followed by the linear SVM (220) and the character n-gram language model (323), which recorded a value 0.52 percentage points lower than the pretrained model with less than three minutes of training on a CPU. For all three methods, 81–86% of errors occurred in the Western given name + Korean surname class, and the specific names where errors were concentrated differed by method. The three models were also applied to all 4,112,253 DBLP author names in PCSS, which took 303 seconds on two GPUs for the pretrained language model and 270 and 1,214 seconds in a single CPU process for the SVM and the character n-gram language model. On the 616,508 of these names that have a score from the external API used at present, the models made the same decision as the API for 99.33%, 99.12%, and 98.75% of the names. The API scores are not ground truth, so these values are agreement rates and not accuracy. Because 79% of the test set consists of synthetic names and labels were assigned according to the same rules as the training data, the reported figures cannot be interpreted as performance in real-world usage.

Code and data: https://github.com/yojun313/NameClassfier

Models (Hugging Face Hub, one repository with the folders qwen3_lora/, svm/, and charlm/): https://huggingface.co/yojun313/korean-name-pattern-classification

Keywords: name classification, romanization, character n-gram, LoRA, linear SVM

## 1. Introduction

PCSS (POSTECH Computer Scientist Search) is a service that finds and displays Korean researcher candidates among authors registered in DBLP. Currently, author names are sent to an external large language model API (Grok) to determine the likelihood of being a Korean name, and the results are reviewed by humans. Since an external request is made for each name, there are calling costs and dependency on external services, and it is also difficult to directly control the decision criteria. This study aims to replace this decision step with a local classifier that takes only the name string as input. Names missed in the candidate selection stage will not be subject to subsequent review, whereas incorrectly selected names will be excluded during the review process, so recall is prioritized over precision.

The subject of judgment is not an individual's nationality or ethnicity, but the romanization pattern of the name string. Kim Minsoo and Min-soo Kim follow the conventions of Korean naming and romanization, while Wei Zhang and Susan Gilbert do not. The gray area occurs in cases like David Kim, where a Korean surname is attached to a Western given name. For users looking to identify Korean researchers abroad, this would be considered positive, while for users seeking only Korean name romanizations, it would be considered negative. Fixing this judgment in the label beforehand would result in a model usable for only one purpose. In this study, this type was separated into an independent class and the task was defined as non-Korean (class 0), Korean (class 1), and Western given name + Korean surname (class 2). Binary judgment is made from the probabilities of the three classes according to the usage policy.

The labeled data required for this task is not publicly available. Sources that can provide romanized names of real Koreans along with nationality information are limited, and the fact that the same Korean name can be represented by multiple romanizations makes dataset construction and evaluation splits difficult. There are even fewer real names that fall into class 2. In this study, we centered on data of real people and secured scale with synthetic data and rule-based labels, and we established procedures to control leakage and label conflicts that may arise in the process.

The following question was set regarding classification methods: How much pretrained language knowledge is needed to classify short strings consisting of two or three words? To investigate this, three methods with different underlying principles were compared. These are a discriminative model fine-tuned from a pretrained language model, a generative model trained solely on character frequencies, and a linear discriminative model using designed features. The three methods share the same training data, the same shared test set, and the same evaluation procedure.

The content of this paper is summarized in three points. First, it describes the procedure for constructing a three-class name dataset consisting of 5.28 million entries, including the entries that cover the variety of Korean spellings, as well as the label conflicts identified during the process and the solutions implemented. Second, it presents a shared test set separated from the training data by name groups of romanization variants. Third, it compares the accuracy, training costs, and error types of the three methods using the same criteria, and applies the three models to all author names in PCSS.

## 2. Related Work

Research on inferring a person's country of origin or ethnic group from their name has shown that name strings contain statistically distinguishable information. Ye et al. [1] learned name embeddings from the distribution of names that appear together in email contact lists and used them for nationality classification. This method relies on large-scale contact data and, given that the classification categories are nationality groups, differs from the current task, which involves determining the romanization pattern of a single name string.

Character n-grams have long been used as a means to capture the linguistic characteristics of short strings. Cavnar and Trenkle [2] classified the language and topic of documents based on the rank differences of character n-gram frequency profiles, and Konstantopoulos [3] trained a character n-gram-based language identification model for personal names, showing that names have distinctive features different from ordinary words. In the smoothing of n-gram language models, the methods of Kneser and Ney [4] and the comparative study by Chen and Goodman [5] are used as standard references. The character n-gram language model and the style-profile scores of the SVM in this study both belong to this line of work. However, unlike previous studies that treated the entire name as a single string, this study divides names into word units and calculates the distribution fit of each word separately. This is because class 2 consists of names that contain words from different cultural backgrounds together in a single name.

LoRA [6] is widely used as a method to adapt pretrained language models to small-scale tasks. Since it fixes the existing weights and trains only low-rank matrices, fine-tuning is possible with few trainable parameters. In this study, LoRA was applied to the 0.6B-scale base model of Qwen3 [7]. The linear SVM has low training cost on high-dimensional sparse features and is easy to apply to large-scale data [8], and it has been used as a baseline model for text classification combined with character n-gram features.

As far as the authors were able to confirm, no study has been found that takes Korean names written in Roman letters, treats the romanization combining a Western given name and a Korean surname as an independent class, and compares multiple types of methods on the same test set.

## 3. Data

### 3.1 Sources

The data consists of six components (Table 1). There are two types of data on real people. The personal names collected from Wikidata are divided into Korean names and other names based on nationality information. From the official athlete rosters of World Aquatics and World Rowing, non-Korean names were collected based on the nationality field recorded in the rosters. For synthetic data, we used names from country-specific synthetic person data released by NVIDIA, as well as data obtained by converting synthetic Korean names into Roman letters. The fifth component is names composed directly in this study to supplement class 2, and the sixth is entries that cover the variety of Korean spellings, described in Section 3.5.

Table 1. Data sources

| Source | Type | Count | Label basis |
|---|---|---:|---|
| Wikidata | Real people | 268,974 | Nationality |
| Official athlete rosters | Real people | 105,597 | Nationality field of the roster |
| NVIDIA country-specific synthetic persons | Synthetic | 2,406,132 | Country of the synthetic person |
| Romanization of synthetic Korean names | Synthetic | 1,859,438 | Original Korean name |
| Western given name + Korean surname combinations | Synthetic | 148,526 | Combination rule |
| Korean spelling coverage entries (Section 3.5) | Synthetic | 492,081 | Spelling tables and combination rule |
| Total | | 5,280,748 | |

The number of names of real people is 374,571, which accounts for 7.1% of the total. Language models were not used for labeling.

### 3.2 Romanization Augmentation and Splits

Among the real Korean names obtained from Wikidata, 23,320 remained in class 1. Considering that this scale makes it difficult to learn the diversity of Korean name romanization, each synthetic Korean name was converted into multiple romanizations. The variations were made across three axes: the romanization of the surname (Gang, Kang), the romanization style of the given name (Gwanho, Gwan-ho, Gwan Ho), and the order of the surname and given name. For approximately 159,000 names, an average of about 12 romanizations were created per name.

If multiple romanizations of the same name exist, one romanization could go into training while another goes into evaluation during random splitting. To prevent this, the romanizations were linked into name groups and split by group. Romanizations were linked into one group if the normalized strings were the same, if the strings were the same after removing spaces, hyphens, or punctuation, if the result was the same after sorting the word order, if the Wikidata identifier was the same, or if the original Korean name was the same. Groups containing both Korean and non-Korean labels, totaling 1,068 groups, were entirely excluded. Additionally, 23,978 cases in groups connected to an existing binary benchmark of real people (30,550 cases) were excluded from all splits. The split was approximately 8:1:1 by group, and the results for the whole dataset, including the entries of Section 3.5, are shown in Table 2.

Table 2. Counts by split (after separating the shared test set)

| Split | Total | Class 0 | Class 1 | Class 2 |
|---|---:|---:|---:|---:|
| train | 4,283,816 | 2,210,152 | 1,936,069 | 137,595 |
| validation | 534,030 | 276,787 | 240,653 | 16,590 |
| Internal test | 462,902 | 266,844 | 187,313 | 8,745 |

### 3.3 Three-Class Labels

Labels are determined by the Korean/foreign distinction of the source and by dictionaries. There are two dictionaries: a Korean surname dictionary and a Western given name dictionary. The Korean surname dictionary was created by counting, for each spelling appearing in the surname position in the data on real people, its occurrences in Korean and foreign data, and only surnames with a Korean share (Korean count + 0.5) / (total count + 1) of 0.5 or higher were treated as target surnames for class 2. Lee (0.79) is included, while Yang, Chang, Ma, Yi, Jin, etc., are excluded. Lim (0.51), Song (0.55), and Chung (0.57) are close to the threshold. The Western given name dictionary consists of 7,677 spellings drawn from the given-name frequencies in data from the US, UK, Canada, Australia, New Zealand, and Ireland.

A name from a Korean source is class 1 if its given-name part contains no Western given name. A name from either a Korean or a foreign source is classified as class 2 if its given-name part contains a Western given name and the surname is a target surname. All other names from foreign sources are class 0. Cases where a Western given name is attached to a non-target surname in a foreign source, like Jacob Chang, or cases where a Western given name is mixed with another name that is not Korean-style, like Eugene Seng Lee, are also classified as class 0. The position of the surname follows the word order information of the source if available; if not, the last word is considered the surname. The 3,029 cases that were difficult to determine by rule, such as when it was uncertain whether the given-name spelling was Western, were excluded from training.

Using this rule, only 3,844 instances of class 2 were found from the existing sources. The shortfall was supplemented by combining Western given names with Korean surnames. We used 1,560 given names appearing at least 50 times in the Western given name dictionary and 145 target surnames, sampling the given names in proportion to the square root of their frequency and the surnames in proportion to the 0.75th power of their frequency among real Koreans to reduce the concentration on common spellings. There are five combination forms: given name and surname (Johnny Song, 49.0%), given name, Korean-style name, and surname (Marc Sunbok Lee, 24.7%), given name, initial, and surname (Calvin M. Jang, 14.0%), Korean-style name, given name, and surname (Minsoo Daniel Kim, 8.2%), and given name and uppercase surname (David KIM, 4.1%). The 148,526 synthesized instances were split based on the Western given names so that the same Western given name appeared in only one of train, validation, or test.

The initial configuration also included surname-first class 2 names (Lee Vicki). However, foreign sources contain names like Kim Wilson, where the first word has the same spelling as a Korean surname and the last word is the surname, and according to the rules these are class 0. The two types have the same form, "Korean surname spelling + Western-style word," so they cannot be distinguished by the string alone, and the same form had been assigned different labels. To resolve this conflict, class 2 was limited to romanizations where the given name comes first and the surname last, and 28,822 surname-first class 2 entries were removed. The removed names were not moved to class 0 because they could be romanizations of real overseas Koreans. Class 1 keeps both word orders.

Label quality was checked in two ways. We examined eight invariants across the entire dataset, including the correspondence between rule identifiers and labels and group overlap between splits, and found no violations. When a single language model, without seeing the labels, was asked to judge a sample of 3,224 cases extracted per rule and the results were compared, the count-weighted agreement rate was 99.7%. This sample inspection was conducted on the data before the word-order correction, and a comparison with human-assigned labels could not be made. The area where discrepancies were concentrated was class 2 found from foreign sources. It was confirmed that names of Vietnamese, Cambodian, and Indian origin included in US data were entered into the Western given name dictionary, resulting in class 2 labels being assigned to names such as Cuc Lim, Socheata Lim, and Kalpeshkumar Baik. This error remains uncorrected.

### 3.4 Shared Test Set

To compare the three methods under the same criteria, 30,000 cases were separated from the internal test split to serve as the shared test set. There are 10,000 cases per class. Entire name groups were selected, and up to three romanizations per group were included in the test set, with the remaining 32,365 romanizations of the selected names removed from the data. For names of real people and source-based class 2, which had fewer cases, only up to half of the available amount was used. The composition is shown in Table 3.

Table 3. Composition of the shared test set

| Class | Category | Count |
|---:|---|---:|
| 0 | Real people (Wikidata 3,466, athlete rosters 1,534) | 5,000 |
| 0 | Synthetic persons | 5,000 |
| 1 | Real people (Wikidata) | 1,205 |
| 1 | Romanization of synthetic Korean names | 8,795 |
| 2 | Names found in existing sources | 224 |
| 2 | Western given name + Korean surname combinations | 9,776 |

Names of real people account for 6,216 cases (20.7%), a higher proportion than in the entire dataset. However, there are only 11 real people in class 2. After the separation, it was confirmed that the same names and the same groups do not appear between the shared test set and the train, validation, and internal test splits. The Western given names used in synthetic class 2 do not appear in class 2 of the training data due to the split design, so this stratum measures generalization to previously unseen Western given names.

### 3.5 Korean Spelling Coverage

The romanization augmentation of Section 3.2 writes each surname with at most two spellings and the given name with one romanization system. Real Korean names are written in more ways than this. There are rare and older surname spellings (Hahn, Rhim, Bahk, Choy, Namkoong), given names in older or personal spellings or written as separate syllables (Younghwan, Hung Soon, Kwang Moo), and names with initials (S. W. Park). The dataset therefore contains 492,081 entries that cover these spellings.

These entries are of four kinds. First, 357,452 entries respell the Korean names of Section 3.2 with another surname spelling and with older or common spellings of the given-name syllables (Young, Hyun), written joined, hyphenated, or as separate syllables (Un Mee Shim). Each of them stays in the name group and split of the name it derives from. Second, 64,069 entries are names composed for surname spellings that have few entries otherwise. The spellings come from a table of 114 Korean surnames with 379 spellings, which includes two-syllable surnames such as Namgung, Jegal, Sunwoo, and Hwangbo. Third, 60,000 entries reduce the given name to initials (Y. G. Heo). These three kinds are class 1 and are labeled by rule A1 (synthetic Korean spelling). Fourth, 10,560 class 2 entries combine a Western given name with one of the surname spellings of this table (Mackenzie Namkoong).

Filters keep these entries from conflicting with the labels of the other components. A candidate is not used as class 1 if any of its words is in the Western given name dictionary or in the list of uncertain given-name spellings, so that a name like Jean Kim remains class 2. This filter dropped 46,487 candidates. A candidate is also dropped if, ignoring case, punctuation, and word order, it matches an entry of another class, a shared test entry, or a name in the binary benchmark. Initials are used only for surname spellings whose Korean share is at least 0.5 or that do not occur in class 0 names, and a single initial requires a share of 0.9. Names in the shared test set and their held-out romanizations are not used, so the shared test set shares no name or name group with these entries either.

## 4. Methods

### 4.1 Qwen3-0.6B and LoRA

Qwen3-0.6B-Base was used as a sequence classifier. Names were tokenized and input into the model, and a linear layer was placed on the hidden state of the last token to obtain logits for the three classes. The weights of the base model were fixed, and LoRA with rank 16 (alpha 32, dropout 0.05) was applied to the q, k, v, o projection matrices of the attention, training only the LoRA matrices and the classification layer. The loss was cross-entropy without class weights.

Training was conducted on 2 GPUs for 3 epochs. AdamW (learning rate 1e-4, weight decay 0.01) and a cosine learning rate schedule (warmup ratio 0.03) were used for optimization. The batch size was 64 per GPU, the maximum input length was 64 tokens, and the computation precision was bf16. Checkpoints were selected based on the validation macro F1 of each epoch. The validation macro F1 scores by epoch were 0.99315, 0.99412, and 0.99476, and the checkpoint from the third epoch was used as the final model. Training took 4 hours and 34 minutes.

### 4.2 Character n-gram Language Model

This method is a generative classifier that keeps a character language model for each class and decides by which model better explains the name. As preprocessing, it performs NFKD decomposition, removes accents, converts to lowercase, joins parts connected by hyphens and apostrophes (Ji-hoon becomes jihoon), and removes characters that are not English letters.

The classification is carried out in three stages. In the first stage, a character 7-gram language model is trained for each class to calculate the log-likelihood log P(name | class) for the entire name. Smoothing uses interpolated Kneser-Ney and the discount is estimated from the data for each order. Class 0 is a mixture of three sub-models for the Chinese region, Japan, and other, mixed with the training-data proportions (4.8%, 0.4%, 94.8%). In the second stage, the name is split into words, and log-likelihood ratios are calculated for each word using models trained on Korean name words and foreign name words. The maximum, minimum, mean, first word value, last word value of these log-likelihood ratios, as well as the number of Korean-style words and the total number of words, are used as features. In the third stage, the two likelihood ratios from the first stage and the seven features from the second stage are standardized and input into a multinomial logistic regression to obtain the probabilities for the three classes. The regression was trained on the validation split.

The reason for having the second stage lies in the structure of class 2. When the entire name is viewed as a single string, the score is determined by the product of character probabilities, so the Western-style part with more letters dominates the judgment. In the per-word scores, the two words of Isaac Jang appear as −21.6 and +6.2, clearly reflecting the composition of one foreign-style word and one Korean-style word, and the model assigns the name to class 2 with P(2) = 0.958.

The settings were chosen solely based on the validation split. The validation split was divided in two by name group, with the regression trained on one side and evaluated on the other, then the roles were swapped and averaged. The chosen settings are n = 7 among the values from 4 to 8, the mixture of sub-models for class 0 instead of a single model, and the word-level features. Configurations that replaced the combination step with gradient boosting and that subdivided the word model into four types were also tried and were not adopted. The final model has approximately 12.9 million n-grams.

### 4.3 Linear SVM and Style-Profile Scores

The model applies LinearSVC to a sparse vector of 332,778 features. Character n-gram TF-IDF and surname-candidate and role features make up 332,772 dimensions, and the remaining six are style-profile scores. The settings are C=1, balanced class weights, primal optimization, tol 1e-4.

The six scores were designed after analyzing the errors of a model that used only the first group of features. All scores are calculated from the per-character log probabilities of character 1–4-gram backoff models trained on names of specific groups. There are three groups: the Korean-style distribution (K) made from the name components of class 1, the Chinese-region distribution (C) made from the class 0 names in the data of Chinese-region countries (CN, HK, TW, MO), and the Western-style distribution (W) made from the first word of class 2 two-word names. Two of the scores are contrasts between the Korean-style and Chinese-region distributions, calculating the difference in K and C log probabilities for the part excluding the surname, once assuming the first word is the surname and once assuming the last word is the surname. The remaining four scores only have values when the last word is a surname candidate; for each name word, the value is calculated by subtracting the maximum of the other two distributions’ scores from one distribution’s score, and then aggregated as the maximum and mean over the words. External name dictionaries or whether the name is listed in a dictionary were not used as features.

These scores come from the statistics of groups divided according to labels, so creating a distribution from the entire training data and calculating scores for the same data causes leakage. The scores of the training rows were calculated using 3-fold cross-fitting. Rows in the same original group and rows sharing the same Western given name component were linked, and folds were assigned by linked group. Each row was scored using a distribution made from the character frequencies of the two folds it did not belong to. For the validation and test data, the distribution learned from the entire training set was applied. The score scaling and smoothing settings, as well as SVM settings, were fixed before checking the results.

The configuration that uses both kinds of scores was chosen on the validation split. The model has a validation macro F1 of 0.9933. Preparing the features and the cross-fitted scores took 510 seconds and fitting the SVM took 194 seconds (114 iterations) on a CPU.

## 5. Experimental Results

### 5.1 Evaluation Procedure

All three methods were trained on the train split and the best configuration was selected using the validation split, after which they were evaluated on the shared test set with the configuration fixed. The main metric is the macro F1 of the three classes. Binary decisions were calculated using two policies. The include policy treats classes 1 and 2 as positive and uses P(1)+P(2) as the score, while the exclude policy treats only class 1 as positive and uses P(1) as the score. The threshold is 0.5. Since SVM outputs margins rather than probabilities, the binary metrics for SVM were calculated from the confusion matrix based on predicted classes.

### 5.2 Overall Results

Table 4 shows the three-class results on the shared test set. The macro F1 scores are 0.9944 for Qwen3 + LoRA, 0.9927 for linear SVM, and 0.9892 for the character n-gram language model, and the numbers of errors are 169, 220, and 323. Qwen3 + LoRA has 51 fewer errors than the SVM and 154 fewer than the character n-gram language model. By class, SVM performed best on class 0, while Qwen3 + LoRA performed best on classes 1 and 2.

Table 4. Three-class results on the shared test set

| Method | macro F1 | Class 0 F1 | Class 1 F1 | Class 2 F1 | Errors |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B + LoRA | 0.9944 | 0.9942 | 0.9964 | 0.9925 | 169 |
| Linear SVM + style-profile scores | 0.9927 | 0.9971 | 0.9905 | 0.9904 | 220 |
| Character n-gram language model | 0.9892 | 0.9878 | 0.9942 | 0.9856 | 323 |

Table 5. Confusion matrices (rows: true class, columns: predicted class)

| True | Qwen3 + LoRA (0 / 1 / 2) | Linear SVM (0 / 1 / 2) | Character n-gram LM (0 / 1 / 2) |
|---:|---|---|---|
| 0 | 9,984 / 15 / 1 | 9,971 / 24 / 5 | 9,951 / 32 / 17 |
| 1 | 6 / 9,993 / 1 | 5 / 9,993 / 2 | 7 / 9,988 / 5 |
| 2 | 95 / 51 / 9,854 | 24 / 160 / 9,816 | 189 / 73 / 9,738 |

All three methods have errors concentrated in class 2. Among all errors, the proportion whose true class is class 2 is 86% (146 cases) for Qwen3 + LoRA, 84% (184 cases) for SVM, and 81% (262 cases) for the character n-gram language model. The directions of the errors differ. The character n-gram language model mostly classified class 2 as non-Korean (189 cases), SVM classified them as Korean (160 cases), and Qwen3 + LoRA erred in both directions, with 95 cases classified as non-Korean and 51 as Korean.

Table 6 shows the binary decision results. The names missed under the include policy (FN) are 29 cases for SVM, 99 cases for Qwen3 + LoRA, and 196 cases for the character n-gram language model. Although the SVM is second in macro F1, it has the highest include recall (0.9986), because most of its class 2 errors are classified as class 1 and remain positive under this policy. Under the exclude policy the same errors become false positives, so the precision of SVM is the lowest at 0.9819.

Table 6. Binary decision results (threshold 0.5)

| Method | Include precision | Include recall | Include F1 | Exclude precision | Exclude recall | Exclude F1 |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B + LoRA | 0.9992 | 0.9950 | 0.9971 | 0.9935 | 0.9993 | 0.9964 |
| Linear SVM + style-profile scores | 0.9986 | 0.9986 | 0.9986 | 0.9819 | 0.9993 | 0.9905 |
| Character n-gram language model | 0.9975 | 0.9902 | 0.9939 | 0.9898 | 0.9987 | 0.9942 |

### 5.3 Effect of Components

In the character n-gram language model, using only the whole-name language model without word-level features yields a macro F1 of 0.9736 and a class 2 F1 of 0.9614 on the shared test set. The final model, which includes word-level features, achieves 0.9892 and 0.9856 respectively, with the class 2 F1 increasing by 2.42 percentage points. For the SVM, the contribution of the style-profile scores was not measured separately with the final model.

### 5.4 Error Analysis

Errors in class 2 are concentrated on a few Western given names. The synthetic class 2 entries of the shared test set use 175 Western given names. Qwen3 + LoRA got 128 of these entries wrong, on 13 of the names, and 98 of the errors came from four names: Mirna (34 of 35 entries), Paulina (29 of 45), Yessenia (24 of 37), and Marcelino (11 of 30). Names containing Mirna were almost all judged as class 1, as were the 8 errors on Junior, while names containing Paulina, Yessenia, and Marcelino were mostly judged as class 0.

In the character n-gram language model, the errors are spread over more names: 242 synthetic class 2 entries were wrong, on 50 of the 175 names. There were many errors for Ron (35 cases), Autumn (25 cases), Lora (24 cases), Vladimir (22 cases), Penelope (11 cases), and Esteban (10 cases). Out of 262 class 2 errors, 233 were names consisting of two words, and the accuracy by form of the synthetic combinations was lowest for the two two-word forms, at 95.9% for given name and surname and 95.8% for given name and uppercase surname, while the three-word forms were at 98.7% or higher. Cases where class 2 was considered non-Korean include Vladimir Park, Pilar Chung, Jalen Lim, and cases considered Korean include Ron Son, Ron Jun. The per-word scores are −42.4 and +6.4 for Vladimir Park, which was assigned to class 0 with P(0) = 0.670, and −0.7 and +4.0 for Ron Son, which was assigned to class 1.

The SVM got 176 synthetic class 2 entries wrong, on 12 of the names. Most of them came from five names judged as class 1, Autumn (47 of 58 entries), Dillon (33 of 42), Pilar (32 of 37), Reina (28 of 42), and Keri (14 of 43), and from Jalen (11 of 55), which was judged as class 0.

There are names that overlap between methods and names that do not. Autumn caused errors in all three methods (6 cases for Qwen3 + LoRA, 48 for SVM, and 25 for the character n-gram language model). Pilar and Dillon caused errors in both the SVM and the character n-gram language model, but in opposite directions: the SVM judged them as Korean (32 and 33 cases) and the character n-gram language model as non-Korean (8 and 9 cases). On the other hand, Qwen3 + LoRA did not make a single mistake with names containing Ron, Lora, Vladimir, Pilar, or Dillon, and the other two methods made none with Mirna, Paulina, Yessenia, or Marcelino.

Among the 224 cases of class 2 found from existing sources, Qwen3 + LoRA got 18 wrong, the character n-gram language model got 20 wrong, and SVM got 8 wrong. Of the 18 cases for Qwen3 + LoRA, 15 were judged as class 0. This includes types that were confirmed as labeling errors in Section 3.3, such as Cuc Lim, Socheata Lim, and Kalpeshkumar Baik, and the other two methods also classified the same names as class 0.

Errors in class 0 are few in number but biased toward real people. Of the 49 class 0 errors made by the character n-gram language model, 35 were names of real people; the figures are 20 of 29 for the SVM and 11 of 16 for Qwen3 + LoRA. The character n-gram language model classified names like Thomas Ye and Alex Yoong, which have a Chinese-region surname attached to a Western given name, as class 2, while names like Si Hui LEE and Y. M. Choi were classified as class 1 by all three methods.

### 5.5 Results on Names of Real People

The results of looking at only names of real people in the shared test set are shown in Table 7. The accuracy for the 1,205 real Korean names is 0.998 or higher for all three methods and is at the level of the synthetic Korean names of the same models (Qwen3 + LoRA 0.9993, SVM 0.9992, character n-gram language model 0.9989). A gap appears in class 0: the accuracy on real non-Korean names is lower than on synthetic non-Korean names for every method (0.9978 against 0.9990 for Qwen3 + LoRA, 0.9960 against 0.9982 for SVM, and 0.9930 against 0.9972 for the character n-gram language model).

Table 7. Results on names of real people in the shared test set

| Subset | Count | Qwen3 + LoRA | Linear SVM | Character n-gram LM |
|---|---:|---:|---:|---:|
| Errors on all real people | 6,216 | 13 cases | 20 cases | 38 cases |
| Class 0 real people accuracy | 5,000 | 0.9978 | 0.9960 | 0.9930 |
| Class 1 real people accuracy | 1,205 | 0.9992 | 1.0000 | 0.9983 |
| Errors on Chinese-region source names | 756 | 8 cases | 14 cases | 23 cases |

In the existing binary benchmark consisting only of real people (30,550 cases, 2,819 positives), the character n-gram language model and the SVM were evaluated, with class 1 considered positive. For the character n-gram language model the precision was 0.9327, recall 0.9933, and F1 0.9620, and 183 of the 202 false positives were names of real people from the Chinese region. For the SVM the precision was 0.9410, recall 0.9957, and F1 0.9676, with 176 false positives. Qwen3 + LoRA was not evaluated on this benchmark.

### 5.6 Training and Inference Cost

The training time was 165 seconds on CPU for fitting the character n-gram language model on 4.28 million names, 194 seconds on CPU for SVM fitting after 510 seconds of feature and score preparation, and 4 hours 34 minutes on two GPUs for Qwen3 + LoRA, with a peak of 5.0 GiB of memory per GPU. The training time for SVM does not include the work spent designing the features. Inference speed was measured in the run on the 4,112,253 PCSS author names described in Section 5.7. Qwen3 + LoRA ran on two NVIDIA A100 80GB GPUs in parallel, with one process per GPU, bf16 precision, the LoRA adapter merged into the base model, and a batch size of 2,048. Inference took 303 seconds, which is 13,590 names per second (6,795 per GPU), with a peak of 6.78 GiB of memory per GPU. The SVM took 270 seconds (15,213 names per second) and the character n-gram language model 1,214 seconds (3,387 names per second), each in a single process on a 32-core CPU server. The inference speed of Qwen3 + LoRA on a CPU and the memory usage of the two CPU methods were not measured.

### 5.7 Run on All PCSS Author Names

The three models were applied to all 4,112,253 author names in PCSS, which are the author names of DBLP. For 616,508 of these names (15.0%), PCSS holds a score from the external API that it uses at present, and a name counts as Korean for the API when the score is 0.5 or higher. This is the case for 27,135 names, 4.4% of the scored names. The remaining 3,495,745 names have no score. Table 8 shows the predicted classes and the running time. The models assign 96.1–96.6% of the names to class 0. Under the include policy, Qwen3 + LoRA calls 141,104 names Korean (3.43%), the SVM 147,399 (3.58%), and the character n-gram language model 161,354 (3.92%).

Table 8. Predicted classes and inference time on the 4,112,253 PCSS author names (Qwen3 + LoRA on two GPUs, the other two methods in one CPU process)

| Method | Class 0 | Class 1 | Class 2 | Korean (include) | Korean (exclude) | Time (s) | Names per second |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B + LoRA | 3,971,234 (96.57%) | 130,636 (3.18%) | 10,383 (0.25%) | 141,104 | 130,606 | 303 | 13,590 |
| Linear SVM + style-profile scores | 3,964,854 (96.42%) | 135,380 (3.29%) | 12,019 (0.29%) | 147,399 | 135,380 | 270 | 15,213 |
| Character n-gram language model | 3,951,288 (96.09%) | 141,480 (3.44%) | 19,485 (0.47%) | 161,354 | 141,185 | 1,214 | 3,387 |

Table 9 compares the decisions of each model with those of the API on the 616,508 scored names. Under the include policy the decision is the same for 99.33% of the names for Qwen3 + LoRA, 99.12% for the SVM, and 98.75% for the character n-gram language model. The API scores are not ground truth, so these values are agreement rates and not accuracy. They are also dominated by the names that both sides call non-Korean, which are 94–95% of the scored names. Of the 27,135 names that the API calls Korean, the models call 96.2%, 96.4%, and 96.9% Korean. In the other direction, of the scored names that a model calls Korean (29,200, 30,637, and 33,183), the API calls 89.4%, 85.4%, and 79.3% Korean. All three models call more names Korean than the API does. The disagreements lie mainly in the middle of the score range. The models call 13.6–24.7% of the 14,908 names with a score of 0.05–0.45 Korean, and 58.4–66.4% of the 1,822 names with a score of 0.5–0.65. Of the 17,477 names with a score of 1, the models call between 17,446 and 17,465 Korean, and of the 574,465 names with a score of 0, they call 1,061 (Qwen3 + LoRA), 1,723 (SVM), and 3,191 (character n-gram language model) Korean. Among the 3,495,745 names without a score, the models call 111,904, 116,762, and 128,171 names Korean.

Table 9. Agreement with the API decisions on the 616,508 scored names (the API calls a name Korean when its score is 0.5 or higher; agreement is not accuracy)

| Method | Policy | Same decision | Both Korean | API only | Model only | Neither |
|---|---|---:|---:|---:|---:|---:|
| Qwen3 + LoRA | Include | 99.33% | 26,108 | 1,027 | 3,092 | 586,281 |
| Qwen3 + LoRA | Exclude | 99.19% | 24,407 | 2,728 | 2,236 | 587,137 |
| Linear SVM | Include | 99.12% | 26,169 | 966 | 4,468 | 584,905 |
| Linear SVM | Exclude | 99.00% | 24,385 | 2,750 | 3,438 | 585,935 |
| Character n-gram LM | Include | 98.75% | 26,303 | 832 | 6,880 | 582,493 |
| Character n-gram LM | Exclude | 98.84% | 24,415 | 2,720 | 4,401 | 584,972 |

The disagreements were not reviewed by a person. To characterize them, we read part of the lists and picked a few examples by hand; the examples were not verified, and no one's nationality was looked up. Of the 3,092 names that only Qwen3 + LoRA calls Korean, 2,237 are predicted as class 1 and 844 as class 2. The class 2 names that we read are typically a Western given name with a Korean surname spelling, to which the API gave a score just below 0.5 (Stephanie Lee, Jessica Hwang, both 0.4). The class 1 names include short names made of syllables that also occur in Chinese names (Bo Gu, Han Ye), which all three models read as Korean. The names that only the API calls Korean include names in which Kim or Lee is the first word and the last word is a Western surname (Kim Bruce, Lee Whitmore), names with a score of 0.5–0.65 that follow Chinese romanization (Jiyun Li, read as class 0 by Qwen3 + LoRA and the SVM), and names that look Korean and that one model missed (Jeany Son by Qwen3 + LoRA, Hyojin Bahng by the SVM). The examples suggest that both the API and the models make errors, but the proportions are not known.

The decisions of the three models were also compared with each other. Over all 4,112,253 names and under the include policy, 133,925 names are called Korean by all three models, 10,908 by two, 26,266 by one, and 3,941,154 by none. The decision is the same for 99.61% of the names between Qwen3 + LoRA and the SVM, 99.27% between Qwen3 + LoRA and the character n-gram language model, and 99.32% between the SVM and the character n-gram language model. The character n-gram language model calls the most names Korean. It calls 25,218 names Korean that Qwen3 + LoRA does not, against 4,968 in the opposite direction, and 21,010 that the SVM does not, against 7,055.

## 6. Discussion

The difference in macro F1 between the pretrained language model and the linear SVM is 0.17 percentage points, and the difference with the character n-gram language model is 0.52 percentage points. The pretrained language model is the most accurate of the three on this test set, but the margin is small, and the two lightweight methods come within about half a percentage point of it with a few minutes of CPU training. That the lightweight methods come this close can be attributed to the nature of the task. Since the inputs are two or three words and the information needed for judgment is contained in the character sequences, it seems that most of that information can be obtained directly by estimating character n-gram statistics from millions of names. However, this interpretation has limitations. Since the test set and training data were created from the same sources and the same rules, methods that fit the training distribution well are advantageous. It cannot be determined from this experiment whether the same ranking will hold for real names with a different distribution. On the PCSS author names in Section 5.7 the three models made the same include decision for 99.27–99.61% of the names, but without human labels that run does not show which of them is more accurate there.

In the character n-gram language model, the change that increased accuracy the most was breaking the name into words: the class 2 F1 score rose from 0.9614 to 0.9856 with the word-level features. The component-level scores of the SVM follow the same idea, although their contribution was not measured separately. Class 2 is defined by a structure in which Western-style words and Korean-style words coexist within a single name, and handling the entire name as one string or one n-gram set dilutes this structure in the aggregation process. Qwen3 + LoRA recorded the highest class 2 F1 without any specific design, possibly because the token-level contextual representation already contains information about word composition. We did not conduct an experiment to directly verify this point.

The phenomenon where errors in class 2 are concentrated on certain Western given names is related to the design of the test set. Western given names in the synthetic class 2 do not appear in class 2 of the training data, so the model has to infer that the name is Western from the character patterns observed in foreign names of class 0. Names like Mirna, Ron, and Lora, which are similar to the romanized representation of Korean syllables, tend to be treated as Korean names, while names like Vladimir, Esteban, Paulina, and Yessenia, which are from outside the English-speaking world, tend to be treated as part of a foreigner's name. That different methods concentrate errors on different names suggests that each method relies on different cues from the names. Since there are many cases where one method gets wrong names that another method gets correct, combining methods has the potential to reduce errors, but the row-level overlap of errors was not tallied.

Cases where class is determined solely by the surname are difficult to resolve using string information. Thomas Ye is class 0 and Vladimir Park is class 2, but the structure of the two names is the same, and the only difference is whether the surname is classified as a Korean surname. For surnames like Lim, Chung, or Song, where the Korean proportion is close to the threshold, the label itself changes depending on how the threshold is set. This type of error is closer to uncertainty arising from the task definition rather than a limitation of the model.

When interpreting the results of the SVM, two things should be considered. The style-profile scores were designed after analyzing the errors that a model without them made on the shared test set. The configuration was selected using only validation, and data leakage during the training process was blocked through cross-fitting; however, it cannot be said that the shared test set was completely unobserved for this model. Also, the Chinese-region distribution was created using the source country information, so it uses more supervision in training than the other two methods that only used the name string and the three-class label.

The run on the PCSS author names shows that the decision step can be carried out locally at this scale. Each of the three models processed all 4.11 million names in between 270 and 1,214 seconds, while scores of the external API exist for 15% of the names. On the scored names the models call 96.2–96.9% of the names that the API calls Korean also Korean, and they call 2,065 to 6,048 more names Korean than the API does. This direction fits the priority on recall in candidate selection, but it also means more names to review, and it cannot be told from this run how many of the additional names are Korean. The API scores are not ground truth, and the names on which a model and the API disagree were not reviewed by a person. The order of the three methods by agreement with the API under the include policy is the same as their order on the shared test set, but agreement with the API is not evidence of accuracy.

The reasons why it is difficult to interpret the figures from this study as performance in real-world usage are as follows. 79% of the shared test set consists of synthetic names, and the labels were assigned using the same rules and dictionaries as the training data. Parts where the rules are incorrect are also treated as correct in the evaluation. Since the class ratio is 1:1:1, the precision differs from values in the DBLP environment, where non-Korean names are the majority. On real DBLP names only the agreement with the external API was measured, and there is no evaluation with human labels. There are only 11 real people in class 2, so there is no basis for judging performance on names of real overseas Koreans. Surname-first romanizations of overseas Koreans were excluded from the data and not evaluated. The fact that accuracy on real non-Korean names is lower than on synthetic ones for all three methods, and that the F1 score on the real-people benchmark was 0.9620 for the character n-gram language model and 0.9676 for the SVM, shows that figures from the synthetic-heavy test set are optimistic.

## 7. Conclusion

We defined a task of classifying the Korean naming and romanization patterns of romanized names into three classes, non-Korean, Korean, and Western given name + Korean surname, and constructed a dataset of 5.28 million entries and a shared test set of 30,000 entries. By grouping romanization variants and splitting by group, we prevented different romanizations of the same name from being divided between training and evaluation. We also identified an issue where surname-first class 2 had the same form as foreign names, causing label conflicts, and thus restricted the word order for class 2. The dataset also contains 492,081 entries that cover rare and older surname spellings, older spellings and spaced syllables of given names, and initials.

The macro F1 on the shared test set for the three methods was 0.9944 for Qwen3-0.6B + LoRA, 0.9927 for linear SVM, and 0.9892 for the character n-gram language model. The pretrained language model was the most accurate, with 169 errors against 220 and 323, and the character n-gram language model came within 0.52 percentage points of it with under three minutes of CPU training. The accuracy of the character n-gram language model was greatly influenced by the design that calculates distribution fit by splitting names into word units. Applied to all 4,112,253 author names in PCSS, the three models finished in 303 seconds on two GPUs and in 270 and 1,214 seconds in one CPU process, and they made the same include decision as the external API for 98.75–99.33% of the 616,508 names that have an API score. The remaining errors are categorized into three types: Western given names seen for the first time, surnames shared across multiple cultures, and label errors.

There is still no evaluation data labeled by humans for real DBLP names. Only the agreement with the external API was measured, the API scores are not ground truth, and the disagreements were not reviewed by a person. This is the biggest limitation of this study. In the future, we plan to re-evaluate the three methods using manually labeled samples that reflect the actual class distribution, and to compare all three methods on the real-people benchmark. There is also work remaining to clean up names from other cultures mixed into the Western given name dictionary and update the shared test set, as well as to analyze overlaps in errors between methods and consider configurations for combining them. The three trained models are published in one repository on the Hugging Face Hub.

## References

[1] J. Ye, S. Han, Y. Hu, B. Coskun, M. Liu, H. Qin, S. Skiena, "Nationality Classification Using Name Embeddings," Proceedings of the ACM Conference on Information and Knowledge Management (CIKM), 2017.

[2] W. B. Cavnar, J. M. Trenkle, "N-Gram-Based Text Categorization," Proceedings of the Symposium on Document Analysis and Information Retrieval (SDAIR), 1994.

[3] S. Konstantopoulos, "Learning Language Identification Models: A Comparative Analysis of the Distinctive Features of Names and Common Words," Proceedings of the International Conference on Language Resources and Evaluation (LREC), 2010. https://aclanthology.org/L10-1313/

[4] R. Kneser, H. Ney, "Improved Backing-off for M-gram Language Modeling," Proceedings of the IEEE International Conference on Acoustics, Speech, and Signal Processing (ICASSP), 1995.

[5] S. F. Chen, J. Goodman, "An Empirical Study of Smoothing Techniques for Language Modeling," Computer Speech & Language, vol. 13, no. 4, 1999.

[6] E. J. Hu, Y. Shen, P. Wallis, Z. Allen-Zhu, Y. Li, S. Wang, L. Wang, W. Chen, "LoRA: Low-Rank Adaptation of Large Language Models," arXiv:2106.09685, 2021.

[7] A. Yang et al., "Qwen3 Technical Report," arXiv:2505.09388, 2025.

[8] R.-E. Fan, K.-W. Chang, C.-J. Hsieh, X.-R. Wang, C.-J. Lin, "LIBLINEAR: A Library for Large Linear Classification," Journal of Machine Learning Research, vol. 9, 2008.
