// src/components/ui/button.tsx
import React from "react";

export type ButtonProps = React.ButtonHTMLAttributes<HTMLButtonElement> & {
  size?: "sm" | "md" | "lg" | string;
  variant?: "primary" | "secondary" | string;
};

export const Button: React.FC<ButtonProps> = ({ children, size = "md", variant = "primary", className = "", ...rest }) => {
  // map size/variant to classes (simple example)
  const sizeClass = size === "sm" ? "px-3 py-1 text-sm" : size === "lg" ? "px-6 py-3 text-lg" : "px-4 py-2";
  const variantClass = variant === "secondary" ? "bg-gray-200 text-gray-800" : "bg-cyan-500 text-white";
  return (
    <button {...rest} className={`${sizeClass} ${variantClass} rounded ${className}`}>
      {children}
    </button>
  );
};

export default Button;
