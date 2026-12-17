const $ = id => document.getElementById(id);

// Navigation
document.querySelectorAll(".tab").forEach(tab => {
    tab.addEventListener("click", () => {
        document.querySelectorAll(".tab").forEach(t =>
            t.classList.remove("active")
        );

        document.querySelectorAll(".page").forEach(p =>
            p.classList.add("hidden")
        );

        tab.classList.add("active");
        $(tab.dataset.page).classList.remove("hidden");
    });
});

// Example questions
document.querySelectorAll(".example").forEach(button => {
    button.addEventListener("click", () => {
        $("question").value = button.dataset.question;
    });
});

function element(tag, text, className = "") {
    const node = document.createElement(tag);
    node.textContent = text;
    node.className = className;
    return node;
}

function number(value, digits = 3) {
    return value == null
        ? "N/A"
        : Number(value).toFixed(digits);
}

function addMetric(card, label, value) {
    card.appendChild(element("p", `${label}: ${value}`));
}

// Display inference results
function renderResult(data) {
    const card = element("div", "", "result-card");

    card.appendChild(element(
        "h2",
        data.router === "baseline"
            ? "Baseline V1"
            : "Proposed Router"
    ));

    addMetric(card, "Selected model", data.selected_model);

    addMetric(card, "Router latency",
        number(data.router_latency_ms) + " ms");

    addMetric(card, "Inference latency",
        number(data.inference_latency_seconds) + " s");

    addMetric(card, "Total latency",
        number(data.total_latency_seconds) + " s");

    if (data.router === "baseline") {
        addMetric(card, "Large model probability",
            number(data.large_model_probability));

        addMetric(card, "Threshold", data.threshold);
    }

    if (data.router === "proposed") {
        addMetric(card, "Lambda", data.lambda);

        addMetric(card, "Detected format", data.format);

        addMetric(card, "Expected accuracy gain",
            number(data.expected_gain_from_large));

        addMetric(card, "Expected extra latency",
            number(data.expected_extra_latency_s) + " s");

        addMetric(card, "Utility score", number(data.score));
    }

    addMetric(card, "Input tokens",
        data.usage?.prompt_tokens ?? "N/A");

    addMetric(card, "Output tokens",
        data.usage?.completion_tokens ?? "N/A");

    addMetric(card, "Finish reason", data.finish_reason);

    card.appendChild(element("h3", "Generated Answer"));

    card.appendChild(element("div", data.answer, "answer"));

    $("results").appendChild(card);
}

async function predict(question, router) {
    const response = await fetch("/api/predict", {
        method: "POST",
        headers: {
            "Content-Type": "application/json",
            "X-Router-Request": "1"
        },
        body: JSON.stringify({question, router})
    });

    const data = await response.json();

    if (!response.ok) {
        throw new Error(data.error || "Request failed");
    }

    return data;
}

// Run live inference
$("submit").addEventListener("click", async () => {
    const question = $("question").value.trim();
    const strategy = $("router").value;

    if (!question) {
        $("status").textContent = "Please enter a question.";
        return;
    }

    $("submit").disabled = true;
    $("results").replaceChildren();

    const routers = strategy === "compare"
        ? ["baseline", "proposed"]
        : [strategy];

    try {
        for (const router of routers) {
            $("status").textContent =
                `Running ${router} router...`;

            renderResult(await predict(question, router));
        }

        $("status").textContent = "Inference completed.";

    } catch (error) {
        $("status").textContent = error.message;

    } finally {
        $("submit").disabled = false;
    }
});

// Load experimental results
async function loadExperiments() {
    try {
        const response = await fetch("/api/experiments");

        if (!response.ok) {
            throw new Error("Could not load experiments");
        }

        const data = await response.json();

        for (const row of data.comparison) {
            const card = element("div", "", "metric-card");

            card.appendChild(element(
                "div", row.Policy, "metric-label"
            ));

            card.appendChild(element(
                "div",
                number(row["Answer Accuracy (%)"], 2) + "%",
                "metric-value"
            ));

            addMetric(card, "Replay latency",
                number(row["Avg Replay Total Latency (s)"]) + " s");

            addMetric(card, "Correct answers",
                row["Correct Answers"]);

            addMetric(card, "Large model usage",
                number(row["Large Selected (%)"], 2) + "%");

            $("experiment-metrics").appendChild(card);
        }

        for (const chart of data.charts) {
            const card = element("div", "", "chart-card");

            card.appendChild(element("h3", chart.title));

            const img = document.createElement("img");

            img.src = chart.url;
            img.alt = chart.title;
            img.loading = "lazy";

            card.appendChild(img);

            $("experiment-charts").appendChild(card);
        }

    } catch (error) {
        $("experiment-metrics").textContent = error.message;
    }
}

loadExperiments();
