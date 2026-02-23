// frontend/src/App.tsx
import { Routes, Route } from "react-router-dom";
import Index from "./pages/Index";

export default function App() {
  return (
    <div className="min-h-screen bg-slate-50">
      <Routes>
        <Route path="/" element={<Index />} />
        <Route path="/individual" element={<div className="p-8">Individual (placeholder)</div>} />
        <Route path="/industry" element={<div className="p-8">Industry (placeholder)</div>} />
      </Routes>
    </div>
  );
}
