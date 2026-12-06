import React from 'react';

export const QedxLogo: React.FC<{ className?: string }> = ({ className = 'w-6 h-6' }) => (
  <svg
    xmlns="http://www.w3.org/2000/svg"
    viewBox="0 0 64 64"
    className={className}
    aria-hidden="true"
  >
    <path
      fill="currentColor"
      d="M 18 8 H 48 L 36 20 H 20 V 36 L 8 48 V 18 Q 8 8 18 8 Z"
    />
    <path
      fill="currentColor"
      fillOpacity={0.44}
      d="M 52 12 V 43 L 57 48 L 48 57 L 43 52 H 12 L 24 40 H 40 V 24 Z"
    />
  </svg>
);
