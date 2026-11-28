const newsInput = document.getElementById("newsInput");
const verifyBtn = document.getElementById("verifyBtn");
const charCount = document.getElementById("charCount");
const errorMessage = document.getElementById("errorMessage");
const resultSection = document.getElementById("resultSection");
const predictionElement = document.getElementById("prediction");
const confidenceElement = document.getElementById("confidence");
const fakeProbability = document.getElementById("fakeProbability");
const trueProbability = document.getElementById("trueProbability");
const ngramsContainer = document.getElementById("ngrams");

let modelPromise;
const modelUrl = new URL("../model.json", document.currentScript.src);

newsInput.addEventListener("input", () => {
    charCount.textContent = `${newsInput.value.length} characters`;
});

function loadModel() {
    if (!modelPromise) {
        modelPromise = fetch(modelUrl).then((response) => {
            if (!response.ok) {
                throw new Error("The prediction model could not be loaded.");
            }
            return response.json();
        }).then((model) => {
            model.vocabulary = new Map(model.terms.map((term, index) => [term, index]));
            return model;
        });
    }
    return modelPromise;
}

function tokenize(text) {
    return (text.toLowerCase().match(/[\p{L}\p{N}_]+/gu) || [])
        .filter((token) => [...token].length >= 2);
}

function classify(text, model) {
    const tokens = tokenize(text);
    const counts = new Map();

    for (let index = 0; index < tokens.length; index += 1) {
        const unigram = tokens[index];
        counts.set(unigram, (counts.get(unigram) || 0) + 1);
        if (index > 0) {
            const bigram = `${tokens[index - 1]} ${unigram}`;
            counts.set(bigram, (counts.get(bigram) || 0) + 1);
        }
    }

    const activeFeatures = [];
    let squaredNorm = 0;
    for (const [term, count] of counts) {
        const featureIndex = model.vocabulary.get(term);
        if (featureIndex === undefined) continue;
        const value = (1 + Math.log(count)) * model.idf[featureIndex];
        activeFeatures.push([featureIndex, value]);
        squaredNorm += value * value;
    }

    const norm = Math.sqrt(squaredNorm);
    let decision = model.intercept;
    const contributions = [];
    if (norm > 0) {
        for (const [featureIndex, rawValue] of activeFeatures) {
            const contribution = (rawValue / norm) * model.coefficients[featureIndex];
            decision += contribution;
            contributions.push([model.terms[featureIndex], contribution]);
        }
    }

    const trueProbability = 1 / (1 + Math.exp(-Math.max(-35, Math.min(35, decision))));
    const isTrue = decision >= 0;
    const importantNgrams = contributions
        .filter(([, contribution]) => isTrue ? contribution > 0 : contribution < 0)
        .sort((left, right) => isTrue ? right[1] - left[1] : left[1] - right[1])
        .slice(0, 10)
        .map(([term]) => term);

    return {
        prediction: isTrue ? "TRUE" : "FAKE",
        true_probability: trueProbability * 100,
        fake_probability: (1 - trueProbability) * 100,
        important_ngrams: importantNgrams,
    };
}

function showNgrams(terms) {
    ngramsContainer.replaceChildren();
    if (!terms.length) {
        ngramsContainer.textContent = "No supporting n-grams found.";
        return;
    }
    for (const term of terms) {
        const tag = document.createElement("span");
        tag.className = "ngram";
        tag.textContent = term;
        ngramsContainer.appendChild(tag);
    }
}

async function verifyNews() {
    const news = newsInput.value.trim();
    errorMessage.textContent = "";
    if (!news) {
        errorMessage.textContent = "Please enter some news text.";
        resultSection.classList.add("hidden");
        return;
    }
    if (news.length > 20000) {
        errorMessage.textContent = "News text is too long. Maximum 20,000 characters.";
        resultSection.classList.add("hidden");
        return;
    }

    verifyBtn.disabled = true;
    verifyBtn.textContent = "Loading model...";
    resultSection.classList.add("hidden");
    try {
        const model = await loadModel();
        verifyBtn.textContent = "Analyzing...";
        const result = classify(news, model);
        predictionElement.textContent = result.prediction === "FAKE" ? "FAKE NEWS" : "TRUE NEWS";
        confidenceElement.textContent = `Model confidence: ${Math.max(result.fake_probability, result.true_probability).toFixed(2)}%`;
        fakeProbability.textContent = `${result.fake_probability.toFixed(2)}%`;
        trueProbability.textContent = `${result.true_probability.toFixed(2)}%`;
        showNgrams(result.important_ngrams);
        resultSection.classList.remove("hidden");
        resultSection.scrollIntoView({ behavior: "smooth", block: "start" });
    } catch (error) {
        errorMessage.textContent = `${error.message} Refresh the page and try again.`;
    } finally {
        verifyBtn.disabled = false;
        verifyBtn.textContent = "Verify News";
    }
}
