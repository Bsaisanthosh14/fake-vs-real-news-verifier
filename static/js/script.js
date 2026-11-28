// Get HTML elements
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


// Character counter
newsInput.addEventListener("input", function () {

    charCount.textContent =
        `${newsInput.value.length} characters`;

});


// Verify news function
async function verifyNews() {

    const news = newsInput.value.trim();

    // Clear previous errors
    errorMessage.textContent = "";

    // Validate input
    if (!news) {
        errorMessage.textContent =
            "Please enter some news text.";
        resultSection.classList.add("hidden");
        return;
    }

    if (news.length > 20000) {
        errorMessage.textContent =
            "News text is too long. Maximum 20,000 characters.";
        resultSection.classList.add("hidden");
        return;
    }

    // Show loading state
    verifyBtn.disabled = true;
    verifyBtn.textContent = "Analyzing...";

    resultSection.classList.add("hidden");

    try {

        // Send news to Flask API
        const response = await fetch("/api/predict", {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                news: news
            })

        });

        const data = await response.json();

        // Handle API errors
        if (!response.ok || !data.success) {
            throw new Error(
                data.error || "Unable to analyze news."
            );
        }

        // Display prediction
        predictionElement.textContent =
            data.prediction === "FAKE"
                ? "FAKE NEWS"
                : "TRUE NEWS";

        // Display confidence
        confidenceElement.textContent =
            `Model confidence: ${data.confidence}%`;

        // Display probabilities
        fakeProbability.textContent =
            `${data.fake_probability}%`;

        trueProbability.textContent =
            `${data.true_probability}%`;

        // Display important n-grams
        ngramsContainer.replaceChildren();

        if (data.important_ngrams.length > 0) {

            data.important_ngrams.forEach(function (term) {

                const span = document.createElement("span");

                span.className = "ngram";
                span.textContent = term;

                ngramsContainer.appendChild(span);

            });

        } else {

            ngramsContainer.textContent =
                "No supporting n-grams found.";

        }

        // Show results
        resultSection.classList.remove("hidden");

        // Scroll to results
        resultSection.scrollIntoView({
            behavior: "smooth",
            block: "start"
        });

    }

    catch (error) {

        errorMessage.textContent = error.message;

    }

    finally {

        // Restore button
        verifyBtn.disabled = false;
        verifyBtn.textContent = "Verify News";

    }

}