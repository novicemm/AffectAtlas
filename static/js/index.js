$(document).ready(function() {
  // Navbar burger (mobile)
  $(".navbar-burger").click(function() {
    $(".navbar-burger").toggleClass("is-active");
    $(".navbar-menu").toggleClass("is-active");
  });

  // Starting one video pauses all the others
  var videos = document.querySelectorAll("video");
  videos.forEach(function(video) {
    video.addEventListener("play", function() {
      videos.forEach(function(other) {
        if (other !== video) other.pause();
      });
    });
  });

  // Comparison slider: one video at a time
  document.querySelectorAll(".video-slider").forEach(function(slider) {
    var slides = slider.querySelectorAll(".slide");
    var dots = slider.parentNode.querySelector(".slider-dots");
    var current = 0;

    function show(index) {
      slides[current].querySelector("video").pause();
      current = (index + slides.length) % slides.length;
      slides.forEach(function(slide, i) {
        slide.classList.toggle("is-current", i === current);
        dots.children[i].classList.toggle("is-current", i === current);
      });
    }

    slides.forEach(function(slide, i) {
      var dot = document.createElement("button");
      dot.setAttribute("aria-label", "Show comparison " + (i + 1));
      dot.addEventListener("click", function() { show(i); });
      dots.appendChild(dot);
    });
    slider.querySelectorAll(".slider-arrow").forEach(function(arrow) {
      arrow.addEventListener("click", function() {
        show(current + Number(arrow.dataset.step));
      });
    });
    show(0);
  });
});
