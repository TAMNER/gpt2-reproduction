(() => {
  const run = globalThis.GPT2DemoResults;
  const parity = globalThis.GPT2Parity;
  const slider = document.querySelector('#checkpoint');
  const stepLabel = document.querySelector('#step-label');
  const lossValue = document.querySelector('#loss-value');
  const parameterValue = document.querySelector('#toy-parameters');
  const probabilityList = document.querySelector('#probabilities');
  const lossLine = document.querySelector('#loss-line');
  const currentLine = document.querySelector('#current-line');
  const currentPoint = document.querySelector('#current-point');

  const checkpoints = run.checkpoints;
  const width = 600;
  const left = 10;
  const right = width - 10;
  const top = 16;
  const bottom = 145;
  const losses = checkpoints.map((checkpoint) => checkpoint.validation_loss);
  const minimum = Math.min(...losses);
  const maximum = Math.max(...losses);
  const range = maximum - minimum || 1;
  const pointFor = (index) => ({
    x: left + (right - left) * index / Math.max(1, checkpoints.length - 1),
    y: bottom - (bottom - top) * (losses[index] - minimum) / range,
  });
  lossLine.setAttribute('d', checkpoints.map((_, index) => {
    const point = pointFor(index);
    return `${index === 0 ? 'M' : 'L'}${point.x.toFixed(2)} ${point.y.toFixed(2)}`;
  }).join(' '));

  slider.max = String(checkpoints.length - 1);
  slider.value = String(checkpoints.length - 1);
  parameterValue.textContent = run.parameter_count.toLocaleString('en-GB');
  document.querySelector('#full-parameters').textContent = parity.parameters.toLocaleString('en-GB');
  document.querySelector('#logit-error').textContent = parity.max_logit_error.toExponential(2);
  document.querySelector('#loss-difference').textContent = parity.loss_error.toExponential(2);

  function characterName(character) {
    if (character === ' ') return 'space';
    if (character === '\n') return 'line break';
    if (character === '\t') return 'tab';
    return `'${character}'`;
  }

  function update() {
    const index = Number(slider.value);
    const checkpoint = checkpoints[index];
    const point = pointFor(index);
    stepLabel.textContent = `Step ${checkpoint.step}`;
    lossValue.textContent = checkpoint.validation_loss.toFixed(4);
    currentLine.setAttribute('x1', point.x.toFixed(2));
    currentLine.setAttribute('x2', point.x.toFixed(2));
    currentPoint.setAttribute('cx', point.x.toFixed(2));
    currentPoint.setAttribute('cy', point.y.toFixed(2));

    probabilityList.replaceChildren(...checkpoint.next_characters.map((entry) => {
      const row = document.createElement('li');
      const character = document.createElement('span');
      const track = document.createElement('span');
      const fill = document.createElement('span');
      const value = document.createElement('span');
      const percentage = entry.probability * 100;
      row.className = 'probability-row';
      character.className = 'probability-char';
      character.textContent = characterName(entry.character);
      character.title = `Character ${characterName(entry.character)}`;
      track.className = 'probability-track';
      track.setAttribute('aria-hidden', 'true');
      fill.className = 'probability-fill';
      fill.style.width = `${Math.max(0, Math.min(100, percentage))}%`;
      track.append(fill);
      value.className = 'probability-value';
      value.textContent = `${percentage.toFixed(1)}%`;
      row.setAttribute('aria-label', `${characterName(entry.character)}: ${percentage.toFixed(1)} percent`);
      row.append(character, track, value);
      return row;
    }));
  }

  slider.addEventListener('input', update);
  update();
})();
