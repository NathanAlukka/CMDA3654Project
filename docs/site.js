// Add the final URLs here. Empty values display honest, non-clickable placeholders.
const projectLinks = {
  code: '',
  paper: '',
  slides: ''
};
const resources = ['code', 'paper', 'slides'];
document.querySelectorAll('#material-links article').forEach((card, index) => {
  const url = projectLinks[resources[index]];
  if (!url) return;
  try {
    const parsed = new URL(url);
    if (!['https:', 'http:'].includes(parsed.protocol)) return;
    const link = document.createElement('a');
    link.href = parsed.href;
    link.className = 'material-link';
    link.textContent = ['View project code', 'Read the final paper', 'View presentation slides'][index];
    card.querySelector('.pending').replaceWith(link);
  } catch (_) {
    // Keep the placeholder when a URL is incomplete.
  }
});
