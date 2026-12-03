export function downloadJsonFile(data, fileName) {
  const file = new Blob([JSON.stringify(data, null, 2)], {
    type: 'application/json',
  });
  const fileUrl = URL.createObjectURL(file);
  const link = document.createElement('a');
  link.href = fileUrl;
  link.download = fileName;
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.setTimeout(() => URL.revokeObjectURL(fileUrl), 1000);
}
