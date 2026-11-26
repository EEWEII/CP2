# Generation smoke test (validation, `SEC+H`, dense, B = 1000)

Run `20261127-051426_gen-smoke-val-SEC+H-dense-B1000_7d545512`, prompt version 2, model deepseek-flash, 20 questions (5 per answer type of the first annotator, seed 13).

## Answer lengths (words, citations removed)

| Group | n | mean | median | max |
|---|---|---|---|---|
| All answers | 20 | 4.35 | 1.0 | 23 |
| Sample type `extractive` | 5 | 8.4 | 5 | 23 |
| Sample type `abstractive` | 5 | 2.8 | 3 | 5 |
| Sample type `yes_no` | 5 | 1.0 | 1 | 1 |
| Sample type `unanswerable` | 5 | 5.2 | 1 | 22 |
| Gold answers (all annotators) | 37 | 10.24 | 2 | 72 |

Answer kinds: No 2, Unanswerable 8, Yes 1, other 9. Non-exact Yes/No/Unanswerable variants: 0. Answers with citations: 12; invalid citations dropped: 0; cut by max_tokens: 0.

## Answers

| # | Type | Question | Gold (per annotator) | Answer |
|---|---|---|---|---|
| 1 | extractive | What datasets are used in evaluation? | The homographic dataset contains 2,250 contexts, 1,607 of which contain a pun. The heterographic dataset consists of 1,780 contexts with 1,271 containing a pun. / A homographic and heterographic benchmark datasets by BIBREF9. | Homographic dataset and heterographic dataset |
| 2 | extractive | What new fine-tuning methods are presented? | BERT based fine-tuning, Insert nonlinear layers, Insert Bi-LSTM layer, Insert CNN layer / BERT based fine-tuning, Insert nonlinear layers, Insert Bi-LSTM layer, Insert CNN layer | BERT-based fine-tuning and inserting nonlinear layers |
| 3 | extractive | What is a wizard of oz setup? | seeker interacts with a real conversational interface, intermediary (or the wizard) receives the seeker's message and performs different information seeking actions / a setup where the seeker interacts with a real conversational interface and the wizard, an intermediary, performs actions related to the seeker's message | A setup that can simulate an ideal CIS system and thus is useful for collecting high-quality data from real users for CIS research. |
| 4 | extractive | What is the combination of rewards for reinforcement learning? | irony accuracy, sentiment preservation /  irony accuracy and sentiment preservation | irony reward and sentiment reward |
| 5 | extractive | What is the best model? | BiLSTM+CNN(grapheme-level) and BiLSTM+CNN(G)+POS  | fastText_Skip Gram embeddings |
| 6 | abstractive | How do they define robustness of a model? | ability to accurately classify texts even when the amount of prior knowledge for different classes is unbalanced, and when the class distribution of the dataset is unbalanced / Low sensitivity to bias in prior knowledge | Unanswerable |
| 7 | abstractive | How are chunks defined? | Chunks is group of tweets from single account that  is consecutive in time - idea is that this group can show secret intention of malicious accounts. / sequence of $s$ tweets | a sorted sequence of tweets |
| 8 | abstractive | what competitive results did they obtain? | In case of read speech datasets,  their best model got the highest nov93 score of 16.1 and the highest nov92 score of 13.3. In case of Conversational Speech, their best model got the highest SWB of 8.3 and the highest CHM of 19.3.  / On WSJ datasets author's best approach achieves 9.3 and 6.9 WER compared to best results of 7.5 and 4.1 on nov93 and nov92 subsets. On Hub5'00 datasets author's best approach achieves WER of 7.8 and 16.2 compared to best result of 7.3 and 14.2 on Switchboard (SWB) and Callhome (CHM) subsets. | Unanswerable |
| 9 | abstractive | Where does the data come from? | crowsourcing platform / For ins scope data collection:crowd workers which provide questions and commands related to topic domains and additional data the rephrase and scenario crowdsourcing tasks proposed by BIBREF2 is used.  For out of scope data collection:  from workers mistakes-queries written for one of the 150 intents that did not actually match any of the intents and using scoping and scenario tasks with prompts based on topic areas found on Quora, Wikipedia, and elsewhere. | Quora, Wikipedia, and elsewhere |
| 10 | abstractive | How were the tweets annotated? | tweets are annotated with only Favor or Against for two targets - Galatasaray and Fenerbahçe / Unanswerable | Favor or Against |
| 11 | yes_no | Is the system tested on low-resource languages? | Yes / Yes | Yes |
| 12 | yes_no | Do they train their model starting from a checkpoint? | No / No | Unanswerable |
| 13 | yes_no | Is the student reflection data very different from the newspaper data?   | Yes / Yes | Unanswerable |
| 14 | yes_no | Do they compare human-level performance to model performance for their dataset? | No / No | No |
| 15 | yes_no | Did they use a crowdsourcing platform for annotations? | No / Unanswerable | No |
| 16 | unanswerable | Are there elements, other than pitch, that can potentially result in out of key converted singing? | Unanswerable | Unanswerable |
| 17 | unanswerable | What did the best systems use for their model? | Unanswerable | Unanswerable |
| 18 | unanswerable | How do they match words before reordering them? | Unanswerable / CFILT-preorder system | Unanswerable |
| 19 | unanswerable | What language are the reviews in? | Unanswerable / English | Unanswerable |
| 20 | unanswerable | How do their results compare to state-of-the-art? | Unanswerable / Unanswerable | RKS with fastetxt achieved competing results; RKS gave a maximum accuracy of 99.53%, a bench marking result when compared to the literature. |
