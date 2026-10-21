import React, { useEffect } from 'react';

interface PulseItem {
  span: HTMLSpanElement;
  anim?: Animation;
}

export const InteractionFeedback: React.FC = () => {
  useEffect(() => {
    const activePulses = new Set<PulseItem>();

    const handleClick = (event: MouseEvent) => {
      // Respect accessibility and tab visibility
      if (
        document.hidden ||
        window.matchMedia('(prefers-reduced-motion: reduce)').matches ||
        typeof Element.prototype.animate !== 'function'
      ) {
        return;
      }

      // Handle text target nodes via parentElement safely
      const rawTarget = event.target as Node | null;
      const targetElement = rawTarget instanceof Element ? rawTarget : rawTarget?.parentElement;
      if (!targetElement) return;

      const control = targetElement.closest('button, summary');
      if (!control) return;

      // Skip disabled controls
      if (
        control.hasAttribute('disabled') ||
        control.getAttribute('aria-disabled') === 'true' ||
        (control as HTMLButtonElement).disabled
      ) {
        return;
      }

      const rect = control.getBoundingClientRect();
      if (rect.width === 0 && rect.height === 0) return;

      // Determine feedback pulse origin
      const isKeyboard = event.detail === 0 || (event.clientX === 0 && event.clientY === 0);
      let x: number;
      let y: number;

      if (isKeyboard) {
        x = rect.left + rect.width / 2;
        y = rect.top + rect.height / 2;
      } else {
        const clampedX = Math.max(rect.left, Math.min(event.clientX, rect.right));
        const clampedY = Math.max(rect.top, Math.min(event.clientY, rect.bottom));
        x = Math.max(0, Math.min(clampedX, window.innerWidth));
        y = Math.max(0, Math.min(clampedY, window.innerHeight));
      }

      // Bound active pulses to maximum 8
      if (activePulses.size >= 8) {
        const oldest = activePulses.values().next().value;
        if (oldest) {
          try {
            oldest.anim?.cancel();
            oldest.span.remove();
          } catch {
            // no-op
          }
          activePulses.delete(oldest);
        }
      }

      const span = document.createElement('span');
      span.className = 'interaction-feedback';
      span.setAttribute('aria-hidden', 'true');
      span.style.left = `${x}px`;
      span.style.top = `${y}px`;
      document.body.appendChild(span);

      const pulseItem: PulseItem = { span };
      activePulses.add(pulseItem);

      const cleanup = () => {
        span.remove();
        activePulses.delete(pulseItem);
      };

      try {
        const anim = span.animate(
          [
            { opacity: 0.5, transform: 'scale(.55)' },
            { opacity: 0, transform: 'scale(1.5)' },
          ],
          {
            duration: 260,
            easing: 'cubic-bezier(.2,.8,.2,1)',
          }
        );

        pulseItem.anim = anim;

        if (anim.finished) {
          anim.finished.then(cleanup, cleanup);
        } else {
          anim.onfinish = cleanup;
          anim.oncancel = cleanup;
        }
      } catch {
        cleanup();
      }
    };

    document.addEventListener('click', handleClick, true);

    return () => {
      document.removeEventListener('click', handleClick, true);
      for (const pulse of activePulses) {
        try {
          pulse.anim?.cancel();
          pulse.span.remove();
        } catch {
          // no-op
        }
      }
      activePulses.clear();
    };
  }, []);

  return null;
};
