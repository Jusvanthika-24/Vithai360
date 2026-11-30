<script>
async function sendMessage() {

    const soil = document.getElementById("soilInput").value.trim().toLowerCase();
    const location = document.getElementById("locationInput").value.trim().toLowerCase();

    const resultDiv = document.getElementById("result");

    if (!soil || !location) {
        alert("Please enter Soil Type and Location");
        return;
    }

    resultDiv.innerHTML = "⏳ Getting recommendation...";

    try {

        const response = await fetch(
            "http://127.0.0.1:8000/recommend",
            {
                method: "POST",
                headers: {
                    "Content-Type": "application/json"
                },
                body: JSON.stringify({
                    soil,
                    location
                })
            }
        );

        const data = await response.json();

        console.log("Backend Response:", data);

        if (!response.ok || data.error) {
            throw new Error(data.error || "Server Error");
        }

        const weather = data.weather || {};
        const advice = data.advice || {};

        resultDiv.innerHTML = `
            <div style="padding:10px;">

            <h3>🌾 Recommended Crop</h3>
            <p><b>${data.recommended_crop ?? "N/A"}</b></p>

            <h3>📍 Details</h3>
            <p><b>Soil:</b> ${soil}</p>
            <p><b>Location:</b> ${location}</p>
            <p><b>Season:</b> ${data.season ?? "N/A"}</p>

            <h3>🌦 Weather</h3>
            <p>🌡 Temperature: ${weather.temperature ?? "N/A"} °C</p>
            <p>💧 Humidity: ${weather.humidity ?? "N/A"}%</p>
            <p>☁ Condition: ${weather.condition ?? "N/A"}</p>

            <h3>💧 Irrigation</h3>
            <p>${advice.irrigation ?? "Not Available"}</p>

            <h3>🌿 Fertilizer</h3>
            <p>${advice.fertilizer ?? "Not Available"}</p>

            <h3>🐛 Pesticide</h3>
            <p>${advice.pesticide ?? "Not Available"}</p>

            <h3>⏳ Duration</h3>
            <p>${advice.duration ?? "Not Available"}</p>

            </div>
        `;

    } catch (err) {

        console.error(err);

        resultDiv.innerHTML = `
            <div style="color:red;">
                ❌ ${err.message}
            </div>
        `;
    }
}
</script>