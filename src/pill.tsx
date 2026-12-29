import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import { DynamicMicroPill } from "./components/DynamicMicroPill";
import "./index.css";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <DynamicMicroPill />
  </StrictMode>,
);
