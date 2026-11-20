// Client-side UI helpers for Explainable Car Breakdown Assistant

document.addEventListener("DOMContentLoaded", () => {
  const reduceMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // Add a small gloss ripple to pointer clicks without changing form behavior.
  if (!reduceMotion) {
    document.addEventListener("click", (event) => {
      const target = event.target.closest(".btn, button, input[type='submit']");
      if (!target || target.disabled) return;

      const bounds = target.getBoundingClientRect();
      const ripple = document.createElement("span");
      ripple.className = "interaction-ripple";
      ripple.style.left = `${event.clientX - bounds.left}px`;
      ripple.style.top = `${event.clientY - bounds.top}px`;
      target.appendChild(ripple);
      ripple.addEventListener("animationend", () => ripple.remove(), { once: true });
    });

    // Briefly animate the workspace out before following a sidebar section link.
    document.querySelectorAll(".sidebar .nav-link[href]").forEach((link) => {
      link.addEventListener("click", (event) => {
        if (event.button !== 0 || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
        const destination = new URL(link.href, window.location.href);
        if (destination.origin !== window.location.origin || destination.href === window.location.href) return;

        event.preventDefault();
        document.body.classList.add("is-navigating");
        window.setTimeout(() => window.location.assign(destination.href), 130);
      });
    });
  }

  // Symptom counter on Symptom Checker page
  const symptomCheckboxes = document.querySelectorAll(".symptom-checkbox");
  const countBadge = document.getElementById("selectedSymptomCount");
  const symptomForm = document.getElementById("symptomCheckerForm");
  const validationAlert = document.getElementById("symptomValidationAlert");

  if (symptomCheckboxes.length > 0 && countBadge) {
    const updateCount = () => {
      const checked = document.querySelectorAll(".symptom-checkbox:checked").length;
      countBadge.textContent = `${checked} selected`;
      if (checked > 0 && validationAlert) {
        validationAlert.classList.add("d-none");
      }
    };
    symptomCheckboxes.forEach((cb) => cb.addEventListener("change", updateCount));
    updateCount();
  }

  if (symptomForm) {
    symptomForm.addEventListener("submit", (e) => {
      const checked = document.querySelectorAll(".symptom-checkbox:checked").length;
      if (checked === 0) {
        e.preventDefault();
        if (validationAlert) {
          validationAlert.classList.remove("d-none");
          validationAlert.scrollIntoView({ behavior: "smooth", block: "center" });
        }
      }
    });
  }

  // Toggle ad-hoc vehicle fields when "Enter details manually" is chosen
  const vehicleSelect = document.getElementById("vehicleSelect");
  const adhocContainer = document.getElementById("adhocVehicleFields");
  if (vehicleSelect && adhocContainer) {
    const toggleAdhoc = () => {
      if (vehicleSelect.value === "") {
        adhocContainer.classList.remove("d-none");
      } else {
        adhocContainer.classList.add("d-none");
      }
    };
    vehicleSelect.addEventListener("change", toggleAdhoc);
    toggleAdhoc();
  }
});
