const navToggle = document.getElementById("navToggle");
const siteNav = document.getElementById("siteNav");
const themeToggle = document.getElementById("themeToggle");
const quoteForm = document.getElementById("quoteForm");
const emailInput = document.getElementById("emailInput");
const formFeedback = document.getElementById("formFeedback");
const yearEl = document.getElementById("year");

// Eco Dark Mode toggle with localStorage persistence
const applyTheme = (theme) => {
  const isDark = theme === "dark";
  document.documentElement.setAttribute("data-theme", theme);
  document.body.setAttribute("data-theme", theme);
  if (themeToggle) {
    themeToggle.setAttribute("aria-pressed", String(isDark));
    const icon = themeToggle.querySelector(".theme-icon");
    const label = themeToggle.querySelector(".theme-label");
    if (icon) icon.textContent = isDark ? "☀" : "🌙";
    if (label) label.textContent = isDark ? "Light" : "Dark";
  }
};

const savedTheme = localStorage.getItem("helios-theme") || "light";
applyTheme(savedTheme);

if (themeToggle) {
  themeToggle.addEventListener("click", () => {
    const current = document.documentElement.getAttribute("data-theme");
    const next = current === "dark" ? "light" : "dark";
    localStorage.setItem("helios-theme", next);
    applyTheme(next);
  });
}

if (yearEl) {
  yearEl.textContent = new Date().getFullYear();
}

if (navToggle && siteNav) {
  const closeNav = () => {
    siteNav.classList.remove("open");
    navToggle.setAttribute("aria-expanded", "false");
  };

  navToggle.addEventListener("click", () => {
    const isOpen = siteNav.classList.toggle("open");
    navToggle.setAttribute("aria-expanded", String(isOpen));
  });

  siteNav.querySelectorAll("a").forEach((link) => {
    link.addEventListener("click", closeNav);
  });

  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && siteNav.classList.contains("open")) {
      closeNav();
      navToggle.focus();
    }
  });
}

if (quoteForm && emailInput && formFeedback) {
  quoteForm.addEventListener("submit", (event) => {
    event.preventDefault();
    const email = emailInput.value.trim();

    if (!email || !emailInput.checkValidity()) {
      emailInput.setAttribute("aria-invalid", "true");
      formFeedback.classList.add("is-error");
      formFeedback.textContent = "Please enter a valid email address (e.g. you@example.com).";
      emailInput.focus();
      return;
    }

    emailInput.removeAttribute("aria-invalid");
    formFeedback.classList.remove("is-error");
    formFeedback.textContent = `Thanks! We've sent a custom solar estimate request to ${email}.`;
    quoteForm.reset();
  });
}

// Smooth scroll-reveal animations for subpage cards and sections
const revealItems = document.querySelectorAll(".reveal-item");
if (revealItems.length > 0) {
  if ("IntersectionObserver" in window) {
    const observer = new IntersectionObserver(
      (entries, obs) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("is-visible");
            obs.unobserve(entry.target);
          }
        });
      },
      { threshold: 0.12 }
    );
    revealItems.forEach((item) => observer.observe(item));
  } else {
    revealItems.forEach((item) => item.classList.add("is-visible"));
  }
}
