// src/components/ui/card.tsx
import React from "react";

export type CardProps = React.HTMLAttributes<HTMLDivElement> & {
  className?: string;
  style?: React.CSSProperties;
  children?: React.ReactNode;
};

export const Card: React.FC<CardProps> = ({ className = "", style, children, ...rest }) => {
  return (
    <div {...rest} style={style} className={`bg-white rounded-lg border p-4 shadow-sm ${className}`}>
      {children}
    </div>
  );
};

export default Card;
