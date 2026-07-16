<actor name="human_walking_1">
  <pose>0 0 1 0 0 0</pose>
  <skin>
    <filename>https://fuel.gazebosim.org/1.0/Mingfei/models/actor/tip/files/meshes/walk.dae</filename>
    <scale>0.0125 0.0125 0.0125</scale>
  </skin>
  
  <animation name="walking">
    <filename>https://fuel.gazebosim.org/1.0/Mingfei/models/actor/tip/files/meshes/walk.dae</filename>
    <scale>0.0125 0.0125 0.0125</scale>
    <interpolate_x>true</interpolate_x>
  </animation>

  <script>
    <loop>true</loop>
    <auto_start>true</auto_start>
    <trajectory id="0" type="walking">
      <!-- Đi từ trái sang phải, cách xa robot -->
      <waypoint>
        <time>0</time>
        <pose>8.5 -5 0.02 0 0 0</pose>  <!-- Bên trái tầm nhìn, hướng sang phải -->
      </waypoint>
      <waypoint>
        <time>12</time>
        <pose>13 -5 0.02 0 0 0</pose>  <!-- Bên phải tầm nhìn -->
      </waypoint>
      <waypoint>
        <time>13</time>
        <pose>13 -5 0.02 0 0 3.1416</pose>  <!-- Quay ngược lại -->
      </waypoint>
      <waypoint>
        <time>22</time>
        <pose>8.5 -5 0.02 0 0 3.1416</pose>  <!-- Về vị trí ban đầu -->
      </waypoint>
      <waypoint>
        <time>23</time>
        <pose>8.5 -5 0.02 0 0 0</pose>  <!-- Quay lại hướng ban đầu -->
      </waypoint>
    </trajectory>
  </script>
</actor>

<!-- Human 2: Đi ngang qua gần hơn (từ phải sang trái) -->
<actor name="human_walking_2">
  <pose>0 0 1 0 0 0</pose>
  <skin>
    <filename>https://fuel.gazebosim.org/1.0/Mingfei/models/actor/tip/files/meshes/walk.dae</filename>
    <scale>0.0125 0.0125 0.0125</scale>
  </skin>
  
  <animation name="walking">
    <filename>https://fuel.gazebosim.org/1.0/Mingfei/models/actor/tip/files/meshes/walk.dae</filename>
    <scale>0.0125 0.0125 0.0125</scale>
    <interpolate_x>true</interpolate_x>
  </animation>

  <script>
    <loop>true</loop>
    <auto_start>true</auto_start>
    <trajectory id="0" type="walking">
      <!-- Đi từ phải sang trái, gần robot hơn -->
      <waypoint>
        <time>0</time>
        <pose>14 -3 0.02 0 0 3.1416</pose>  <!-- Bên phải, hướng sang trái -->
      </waypoint>
      <waypoint>
        <time>13</time>
        <pose>8 -3 0.02 0 0 3.1416</pose>  <!-- Bên trái -->
      </waypoint>
      <waypoint>
        <time>14</time>
        <pose>8 -3 0.02 0 0 0</pose>  <!-- Quay ngược -->
      </waypoint>
      <waypoint>
        <time>24</time>
        <pose>14 -3 0.02 0 0 0</pose>  <!-- Về vị trí ban đầu -->
      </waypoint>
      <waypoint>
        <time>25</time>
        <pose>14 -3 0.02 0 0 3.1416</pose>  <!-- Quay lại -->
      </waypoint>
    </trajectory>
  </script>
</actor>

<!-- Human 3: Đi tới lui trước mặt robot -->
<actor name="male_walking3">
  <pose>0 0 1 0 0 0</pose>
  <skin>
    <filename>/home/binhnguyenduc/datn/src/test8/models/Walking_person/meshes/walking.dae</filename>
    <scale>0.5 0.5 0.5</scale>
  </skin>
  <animation name="walking">
    <filename>/home/binhnguyenduc/datn/src/test8/models/Walking_person/meshes/walking.dae</filename>
    <scale>0.5 0.5 0.5</scale>
    <interpolate_x>true</interpolate_x>
  </animation>
  <script>
    <loop>true</loop>
    <auto_start>true</auto_start>
    <trajectory id="0" type="walking">
      <!-- Đi tới lui ngay trước mặt robot -->
      <waypoint>
        <time>0</time>
        <pose>11.5 -1 -1.05 0 0 -1.5708</pose>  <!-- Xa robot, hướng về phía robot -->
      </waypoint>
      <waypoint>
        <time>12</time>
        <pose>11.5 -6 -1.05 0 0 -1.5708</pose>  <!-- Gần robot hơn -->
      </waypoint>
      <waypoint>
        <time>13</time>
        <pose>11.5 -6 -1.05 0 0 1.5708</pose>  <!-- Quay lưng -->
      </waypoint>
      <waypoint>
        <time>22</time>
        <pose>11.5 -1 -1.05 0 0 1.5708</pose>  <!-- Lui ra xa -->
      </waypoint>
      <waypoint>
        <time>23</time>
        <pose>11.5 -1 -1.05 0 0 -1.5708</pose>  <!-- Quay lại -->
      </waypoint>
    </trajectory>
  </script>
</actor>



   <include>
      <uri>https://fuel.gazebosim.org/1.0/MovAi/models/shelf</uri>
      <name>shelf_11</name>
      <pose>9 -5 0 0 -0 0</pose>
    </include>

    <include>
      <uri>https://fuel.gazebosim.org/1.0/MovAi/models/shelf</uri>
      <name>shelf_12</name>
      <pose>12 -5 0 0 -0 0</pose>
    </include>




<!-- Human 4: Đứng im, không cản đường -->
<actor name="male_walking4">
  <pose>0 0 1 0 0 0</pose>
  <skin>
    <filename>/home/binhnguyenduc/datn/src/test8/models/Walking_person/meshes/walking.dae</filename>
    <scale>0.5 0.5 0.5</scale>
  </skin>
  <animation name="walking">
    <filename>/home/binhnguyenduc/datn/src/test8/models/Walking_person/meshes/walking.dae</filename>
    <scale>0.5 0.5 0.5</scale>
    <interpolate_x>true</interpolate_x>
  </animation>
  <script>
    <loop>true</loop>
    <auto_start>true</auto_start>
    <trajectory id="0" type="walking">
      <!-- Đi tới lui ngay trước mặt robot -->
      <waypoint>
        <time>0</time>
        <pose>12 -8 -1.05 0 0 0</pose>  <!-- Xa robot, hướng về phía robot -->
      </waypoint>
      <waypoint>
        <time>100</time>
        <pose>12 -8 -1.05 0 0 0</pose>  <!-- Gần robot hơn -->
      </waypoint>
    </trajectory>
  </script>
</actor>
