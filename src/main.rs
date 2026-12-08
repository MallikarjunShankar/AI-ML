use std::collections::HashMap;
use std::collections::HashSet;
use rand::seq::SliceRandom;
use rand::rngs::StdRng;
use rand::SeedableRng;
use std::error::Error;
use std::time::Instant;

struct NaiveBayes {
    class_counts : HashMap<String, usize>,
    word_counts : HashMap<String, HashMap<String, usize>>,
    total_words : HashMap<String, usize>,
    vocabulary : HashSet<String>,
    total_documents : usize,
    alpha : f64,
}

impl NaiveBayes {
    fn new(alpha : f64) -> Self {
        Self {
            class_counts : HashMap::new(),
            word_counts : HashMap::new(),
            total_words : HashMap::new(),
            vocabulary : HashSet::new(),
            total_documents : 0,
            alpha,
        }
    }

    fn tokenize(text : &str) -> Vec<String> {
        let mut words : Vec<String> = Vec::new();
        let mut current_word = String::new();
        for character in text.chars() {
            if character.is_alphanumeric() {
                current_word.extend(character.to_lowercase());
            } else if !current_word.is_empty() {
                words.push(std::mem::take(&mut current_word));
            }
        }
        if !current_word.is_empty() {
            words.push(current_word);
        }
        words
    }

    fn train(&mut self, label : &str, text : &str) {
        let class = label.to_string();
        let words = Self::tokenize(text);
        *self.class_counts.entry(class.clone()).or_insert(0) += 1;
        self.total_documents += 1;
        *self.total_words.entry(class.clone()).or_insert(0) += words.len();
        let class_word_counts = self.word_counts.entry(class).or_insert_with(HashMap::new);
        for word in words {
            if !self.vocabulary.contains(&word) { self.vocabulary.insert(word.clone()); }
            *class_word_counts.entry(word).or_insert(0) += 1;
        }
    }

    fn calculate_prior(&self, class : &str) -> f64 {
        let class_count = self.class_counts.get(class).copied().unwrap_or(0);
        if self.total_documents == 0 {
            return 0.0
        }
        class_count as f64 / self.total_documents as f64
    }

    fn calculate_likelihood(&self, word : &str, class : &str) -> f64 {
        let word_count = self.word_counts.get(class).and_then(|counts| counts.get(word)).copied().unwrap_or(0);
        let total = self.total_words.get(class).copied().unwrap_or(0);
        let vocabulary_size = self.vocabulary.len();
        let numerator = word_count as f64 + self.alpha;
        let denominator = total as f64 + self.alpha * vocabulary_size as f64;
        numerator/denominator
    }

    fn predict(&self, text : &str) -> String {
        if self.total_documents == 0 { return String::new(); }
        let words = Self::tokenize(text);
        let mut best_class = String::new();
        let mut best_score = f64::NEG_INFINITY;
        for (class, class_count) in &self.class_counts {
            let prior = *class_count as f64 / self.total_documents as f64;
            let mut score = prior.ln();
            for word in &words {
                if !self.vocabulary.contains(word) {
                    continue;
                }
                let likelihood = self.calculate_likelihood(word, class);
                score += likelihood.ln();
            }
            if score > best_score || (score == best_score && *class < best_class) {
                best_score = score;
                best_class = class.clone();
            }
        }
        best_class
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let total_start = Instant::now();
    let mut reader = csv::Reader::from_path("data/dataset.csv")?;
    let headers = reader.headers()?.clone();
    let label_index = headers.iter().position(|header| header == "label").ok_or("Missing 'label' column")?;
    let text_index = headers.iter().position(|header| header == "text").ok_or("Missing 'text' column")?;
    let mut dataset : Vec<(String, String)> = Vec::new();
    let mut skipped = 0;
    for result in reader.records() {
        let record = result?;
        let label = record.get(label_index).ok_or("Missing label value")?.trim().to_string();
        let text = record.get(text_index).ok_or("Missing text value")?.trim().to_string();
        if label.is_empty() || text.is_empty() {
            skipped += 1;
            continue;
        }
        dataset.push((label, text));
    } 
    if dataset.len() < 2 {
        return Err("Dataset must contain at least two valid records".into());
    }
    let load_time = total_start.elapsed();

    let mut rng = StdRng::seed_from_u64(42);
    dataset.shuffle(&mut rng);
    
    let split_index = ((dataset.len() as f64) * 0.8) as usize;
    let split_index = split_index.clamp(1, dataset.len() - 1);
    let (training_data, testing_data) = dataset.split_at(split_index);

    let mut model = NaiveBayes::new(1.0);

    let train_start = Instant::now();
    for (label, text) in training_data {
        model.train(label, text);
    }
    let train_time = train_start.elapsed();

    let test_data: Vec<(&str, &str)> = testing_data
        .iter()
        .map(|(label, text)| (label.as_str(), text.as_str()))
        .collect();

    let mut correct = 0;
    let mut stats : HashMap<String, [usize; 3]> = HashMap::new();

    let test_start = Instant::now();
    for (actual, text) in &test_data {
        let prediction = model.predict(text);
        if prediction == *actual {
            correct += 1;
            stats.entry(actual.to_string()).or_insert([0; 3])[0] += 1;
        } else {
            stats.entry(actual.to_string()).or_insert([0; 3])[2] += 1;
            stats.entry(prediction).or_insert([0; 3])[1] += 1;
        }
    }
    let test_time = test_start.elapsed();

    let accuracy = correct as f64 / test_data.len() as f64 * 100.0;
    let throughput = test_data.len() as f64 / test_time.as_secs_f64();
    let mut classes : Vec<&String> = model.class_counts.keys().collect();
    classes.sort();

    println!("\n========== NAIVE BAYES CLASSIFIER REPORT ==========");
    println!("\n--- Dataset ---");
    println!("Mails read        : {}", dataset.len() + skipped);
    println!("Mails skipped     : {}", skipped);
    println!("Mails used        : {}", dataset.len());
    println!("Training mails    : {}", training_data.len());
    println!("Testing mails     : {}", testing_data.len());
    println!("Vocabulary size   : {}", model.vocabulary.len());
    println!("Classes           : {}", classes.len());

    println!("\n--- Performance ---");
    println!("Mails predicted   : {}", test_data.len());
    println!("Correct           : {}", correct);
    println!("Incorrect         : {}", test_data.len() - correct);
    println!("Accuracy          : {:.2}%", accuracy);

    println!("\n--- Per-Class Metrics ---");
    println!("{:<12} {:>8} {:>10} {:>8} {:>8} {:>9}", "Class", "Prior", "Precision", "Recall", "F1", "Support");
    let mut f1_sum = 0.0;
    for class in &classes {
        let s = stats.get(*class).copied().unwrap_or([0; 3]);
        let precision = if s[0] + s[1] == 0 { 0.0 } else { s[0] as f64 / (s[0] + s[1]) as f64 * 100.0 };
        let recall = if s[0] + s[2] == 0 { 0.0 } else { s[0] as f64 / (s[0] + s[2]) as f64 * 100.0 };
        let f1 = if precision + recall == 0.0 { 0.0 } else { 2.0 * precision * recall / (precision + recall) };
        f1_sum += f1;
        println!("{:<12} {:>8.4} {:>9.2}% {:>7.2}% {:>7.2}% {:>9}", class, model.calculate_prior(class), precision, recall, f1, s[0] + s[2]);
    }
    println!("Macro F1 : {:.2}%", f1_sum / classes.len() as f64);

    println!("\n--- Timing ---");
    println!("Loading time      : {:.2?}", load_time);
    println!("Training time     : {:.2?}", train_time);
    println!("Testing time      : {:.2?}", test_time);
    println!("Throughput        : {:.0} mails/sec", throughput);
    println!("Total time        : {:.2?}", total_start.elapsed());

    println!("\n===================================================");

    Ok(())
}