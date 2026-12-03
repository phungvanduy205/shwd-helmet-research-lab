import './ui.css';
import './refinement.css';
import './camera-dual.css';
import './typography-motion.css';
import './component-polish.css';
import './ui-density.css';
// Final camera corrections must win over the shared polish rules above.
import './camera-verified-fixes.css';
import './modern-polish.css';
import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App';

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>
);
