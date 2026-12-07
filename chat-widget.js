(() => {
  const SESSION_KEY = "helios_adk_session_id";
  const HISTORY_KEY = "helios_adk_messages";

  const QUICK_PROMPTS = [
    "My monthly bill is ₹4,500 — size my solar kW",
    "Compare financing plans",
    "Tell me about the 15-year warranty",
  ];

  const loadHistory = () => {
    try {
      const raw = sessionStorage.getItem(HISTORY_KEY);
      return raw ? JSON.parse(raw) : [];
    } catch {
      return [];
    }
  };

  const saveHistory = (messages) => {
    try {
      sessionStorage.setItem(HISTORY_KEY, JSON.stringify(messages.slice(-30)));
    } catch {
      // Ignore storage quota errors
    }
  };

  const createWidget = () => {
    const root = document.createElement("div");
    root.className = "helios-chat";

    root.innerHTML = `
      <section
        class="helios-chat-panel"
        id="heliosChatPanel"
        aria-label="HeliosGrid Solar Assistant"
        hidden
      >
        <header class="helios-chat-header">
          <div>
            <h2 class="helios-chat-title">HeliosGrid Assistant</h2>
            <p class="helios-chat-subtitle">Powered by Google ADK</p>
          </div>
          <button
            type="button"
            class="helios-chat-close"
            id="heliosChatClose"
            aria-label="Close assistant"
          >
            ✕
          </button>
        </header>

        <div class="helios-chat-messages" id="heliosChatMessages" role="log" aria-live="polite"></div>

        <div class="helios-chat-chips" id="heliosChatChips"></div>

        <div class="helios-chat-attachment" id="heliosChatAttachment" hidden>
          <span class="helios-chat-file-name" id="heliosChatFileName"></span>
          <button
            type="button"
            class="helios-chat-file-clear"
            id="heliosChatFileClear"
            aria-label="Remove attached bill"
          >
            ✕
          </button>
        </div>

        <form class="helios-chat-form" id="heliosChatForm">
          <input
            type="file"
            id="heliosChatFile"
            accept=".pdf,.jpg,.jpeg,.png,.webp"
            hidden
          />
          <button
            type="button"
            class="helios-chat-upload"
            id="heliosChatUploadBtn"
            title="Upload electricity bill (PDF or JPG)"
            aria-label="Upload electricity bill (PDF or JPG)"
          >
            📎
          </button>
          <label for="heliosChatInput" class="sr-only">Ask a question or upload your electricity bill</label>
          <input
            type="text"
            id="heliosChatInput"
            class="form-input"
            placeholder="Ask or upload bill (PDF/JPG)..."
            autocomplete="off"
            required
          />
          <button type="submit" class="btn btn-primary helios-chat-send">Send</button>
        </form>
      </section>

      <button
        type="button"
        class="helios-chat-fab"
        id="heliosChatToggle"
        aria-expanded="false"
        aria-controls="heliosChatPanel"
      >
        <span aria-hidden="true">☀</span>
        <span>Solar Assistant</span>
      </button>
    `;

    document.body.appendChild(root);
    return root;
  };

  const root = createWidget();
  const toggleBtn = root.querySelector("#heliosChatToggle");
  const closeBtn = root.querySelector("#heliosChatClose");
  const panel = root.querySelector("#heliosChatPanel");
  const messagesEl = root.querySelector("#heliosChatMessages");
  const chipsEl = root.querySelector("#heliosChatChips");
  const attachmentBar = root.querySelector("#heliosChatAttachment");
  const fileNameEl = root.querySelector("#heliosChatFileName");
  const fileClearBtn = root.querySelector("#heliosChatFileClear");
  const fileInput = root.querySelector("#heliosChatFile");
  const uploadBtn = root.querySelector("#heliosChatUploadBtn");
  const form = root.querySelector("#heliosChatForm");
  const input = root.querySelector("#heliosChatInput");
  const sendBtn = root.querySelector(".helios-chat-send");

  let selectedFile = null;

  let messages = loadHistory();
  if (messages.length === 0) {
    messages = [
      {
        role: "assistant",
        text: "Hi! I'm the HeliosGrid Solar Assistant. Upload your electricity bill (PDF or JPG) to find the right solar kW size, or ask me about panels, warranty, and financing.",
      },
    ];
    saveHistory(messages);
  }

  const renderMessages = () => {
    messagesEl.innerHTML = "";
    messages.forEach((msg) => {
      const bubble = document.createElement("div");
      bubble.className = `helios-chat-msg helios-chat-msg-${msg.role}`;
      bubble.textContent = msg.text;
      messagesEl.appendChild(bubble);
    });
    messagesEl.scrollTop = messagesEl.scrollHeight;
  };

  const setAttachment = (file) => {
    selectedFile = file || null;
    if (selectedFile) {
      fileNameEl.textContent = `📄 ${selectedFile.name}`;
      attachmentBar.hidden = false;
      input.required = false;
      input.placeholder = "Optional note (e.g. tariff or city)...";
    } else {
      fileInput.value = "";
      fileNameEl.textContent = "";
      attachmentBar.hidden = true;
      input.required = true;
      input.placeholder = "Ask or upload bill (PDF/JPG)...";
    }
  };

  QUICK_PROMPTS.forEach((promptText) => {
    const chip = document.createElement("button");
    chip.type = "button";
    chip.className = "helios-chat-chip";
    chip.textContent = promptText;
    chip.addEventListener("click", () => {
      input.value = promptText;
      form.requestSubmit();
    });
    chipsEl.appendChild(chip);
  });

  const setOpen = (isOpen) => {
    panel.hidden = !isOpen;
    toggleBtn.setAttribute("aria-expanded", String(isOpen));
    if (isOpen) {
      renderMessages();
      input.focus();
    }
  };

  toggleBtn.addEventListener("click", () => {
    setOpen(panel.hidden);
  });

  closeBtn.addEventListener("click", () => {
    setOpen(false);
    toggleBtn.focus();
  });

  uploadBtn.addEventListener("click", () => {
    fileInput.click();
  });

  fileInput.addEventListener("change", () => {
    if (fileInput.files && fileInput.files[0]) {
      setAttachment(fileInput.files[0]);
      input.focus();
    }
  });

  fileClearBtn.addEventListener("click", () => {
    setAttachment(null);
    input.focus();
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !panel.hidden) {
      setOpen(false);
      toggleBtn.focus();
    }
  });

  form.addEventListener("submit", async (event) => {
    event.preventDefault();
    const text = input.value.trim();
    const fileToSend = selectedFile;
    if (!text && !fileToSend) return;

    const userDisplay = fileToSend
      ? text
        ? `📄 ${fileToSend.name}\n${text}`
        : `📄 Uploaded bill: ${fileToSend.name}`
      : text;

    messages.push({ role: "user", text: userDisplay });
    saveHistory(messages);
    renderMessages();

    input.value = "";
    setAttachment(null);
    input.disabled = true;
    uploadBtn.disabled = true;
    sendBtn.disabled = true;

    const loadingMsg = {
      role: "assistant",
      text: fileToSend ? "Analyzing your electricity bill..." : "Thinking...",
    };
    messages.push(loadingMsg);
    renderMessages();

    try {
      const sessionId = sessionStorage.getItem(SESSION_KEY) || "";
      let response;

      if (fileToSend) {
        const formData = new FormData();
        formData.append("file", fileToSend);
        formData.append("message", text);
        if (sessionId) formData.append("session_id", sessionId);

        response = await fetch("/api/analyze-bill", {
          method: "POST",
          body: formData,
        });
      } else {
        response = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            message: text,
            session_id: sessionId || undefined,
          }),
        });
      }

      const data = await response.json();
      if (data.session_id) {
        sessionStorage.setItem(SESSION_KEY, data.session_id);
      }

      messages.pop();
      if (!response.ok || data.error) {
        messages.push({
          role: "error",
          text: data.error || "Unable to reach the HeliosGrid ADK assistant.",
        });
      } else {
        messages.push({ role: "assistant", text: data.reply });
      }
    } catch {
      messages.pop();
      messages.push({
        role: "error",
        text: "Could not connect to the assistant backend. Make sure the FastAPI server is running.",
      });
    } finally {
      saveHistory(messages);
      renderMessages();
      input.disabled = false;
      uploadBtn.disabled = false;
      sendBtn.disabled = false;
      input.focus();
    }
  });

  renderMessages();
})();
